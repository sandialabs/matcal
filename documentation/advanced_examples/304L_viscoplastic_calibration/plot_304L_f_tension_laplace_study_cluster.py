"""
304L stainless steel viscoplastic calibration uncertainty quantification
------------------------------------------------------------------------

.. note::
    Useful Documentation links:

    #. :ref:`UniaxialTensionModels:Uniaxial Tension Models`
    #. :class:`~matcal.core.models.PythonModel`
    #. :class:`~matcal.core.parameter_studies.LaplaceStudy`
    
In this example, we will use MatCal's :class:`~matcal.core.parameter_studies.LaplaceStudy`
to estimate how much the parameters vary from specimen to specimen. 

.. note::
    The embedded Laplace method, its assumptions and its verification are
    described in :ref:`Uncertainty Quantification:Uncertainty Quantification`. It treats each repeat
    test as a specimen with its own parameters, so the estimated covariance
    describes the variability of the material, not the uncertainty of the
    best fit parameters.
        
To begin, we once again reuse the data import, model preparation 
and objective specification for the tension model and rate 
models from the original calibration.    
"""
import numpy as np
import matplotlib.pyplot as plt
from matcal import *

plt.rc('text', usetex=True)
plt.rc('font', family='serif')
plt.rc('font', size=12)
figsize = (4,3)

tension_data = BatchDataImporter("ductile_failure_ASTME8_304L_data/*.dat", 
                                    file_type="csv")
tension_data.set_fixed_state_parameters(displacement_rate=2e-4, temperature=530)
tension_data = tension_data.batch

#%%
# We then manipulate the data to fit our needs and modeling choices. First, 
# we scale the data from ksi to psi units. Then we remove the time field 
# as this has consequences for the finite element model boundary conditions. 
# See :ref:`UniaxialTensionModels:Uniaxial tension solid mechanics boundary conditions`.
tension_data = scale_data_collection(tension_data, "engineering_stress", 1000)
tension_data.remove_field("time")

down_selected_data = DataCollection("down selected data")
for state in tension_data.keys():
   for index, data in enumerate(tension_data[state]):
      down_selected_data.add(data[(data["engineering_stress"] > 36000) &
                                  (data["engineering_strain"] < 0.75)])

#%%
# Next, we plot the data to verify we imported the data as expected.
astme8_fig = plt.figure(figsize=(5,5))
down_selected_data.plot("engineering_strain", "engineering_stress", 
                    figure=astme8_fig)

#%%
# We also import the rate data as we will need to recalibrate 
# the Johnson-Cook parameter :math:`C` since :math:`Y_0` will 
# likely be changing. We put it in a :class:`~matcal.core.data.DataCollection`
# to facilitate plotting.
rate_data_collection = matcal_load("rate_data.joblib")

#%%
# The rate data are stored in ksi. The embedded Laplace study compares the
# raw residuals of all objectives under one noise level, so all stress data
# must use the same units. We convert the rate data to psi to match the
# tension data.
rate_data_collection = scale_data_collection(rate_data_collection, "yield", 1000)

#%%
# The embedded Laplace study treats repeat :math:`j` of every data set as one
# realization and pads data sets with fewer repeats with zero residuals. The
# tension data have 8 tests, while the rate data have 9 to 15 tests per rate.
# Using all rate tests would pad the tension data with 7 realizations of
# zero residuals and bias the tension variability low, so we use the first 8
# rate tests at each rate in the Laplace study.
number_of_repeats = len(down_selected_data[next(iter(down_selected_data))])
laplace_rate_data = DataCollection("rate data for the Laplace study")
for state in rate_data_collection:
    for data in rate_data_collection[state][:number_of_repeats]:
        laplace_rate_data.add(data)

#%%
# Next, we plot the data on with a ``semilogx`` plot to verify it imported 
# as expected.
plt.figure(figsize=(4,3), constrained_layout=True)
def make_single_plot(data_collection, state, cur_idx, label, 
                     color, marker, **kwargs):
    data = data_collection[state][cur_idx]
    plt.semilogx(state["rate"], data["yield"][0],
                marker=marker, label=label, color=color, 
                **kwargs)

def plot_dc_by_state(data_collection, label=None, color=None,
                     marker='o', best_index=None, only_label_first=False, **kwargs):
    for state in data_collection:
        if best_index is None:
            for idx, data in enumerate(data_collection[state]):
                make_single_plot(data_collection, state, idx, label, 
                                 color, marker, **kwargs)
                if ((color is not None and label is not None) or
                    only_label_first):
                    label = None
        else:
            make_single_plot(data_collection, state, best_index, label, 
                             color, marker, **kwargs)
    plt.xlabel("engineering strain rate (1/s)")
    plt.ylabel("yield stress (psi)")
plot_dc_by_state(rate_data_collection)
plt.show()

calibrated_params = matcal_load("voce_calibration_results.serialized")

Y_0 = Parameter("Y_0", 20, 60, 
                calibrated_params["Y_0"])
A = Parameter("A", 100, 400, 
              calibrated_params["A"])
b = Parameter("b", 0, 3, 
              calibrated_params["b"])
C = Parameter("C", -3, -0.5, calibrated_params["C"])

#%%
# The rate model returns the yield stress in psi, like the tension model,
# although :math:`Y_0` is in ksi.
def JC_rate_dependence_model(Y_0, A, b, C, X, ref_strain_rate, rate, **kwargs):
    yield_stresses = np.atleast_1d(Y_0*X*(1+10**C*np.log(rate/ref_strain_rate)))
    yield_stresses[np.atleast_1d(rate) < ref_strain_rate] = Y_0
    return {"yield":1e3*yield_stresses}

rate_model = PythonModel(JC_rate_dependence_model)
rate_model.set_name("python_rate_model")

material_name = "304L_viscoplastic"
material_filename = "304L_viscoplastic_voce_hardening.inc"
sierra_material = Material(material_name, material_filename,
                            "j2_plasticity")

geo_params = {"extensometer_length": 0.75,
               "gauge_length": 1.25, 
               "gauge_radius": 0.125, 
               "grip_radius": 0.25, 
               "total_length": 4, 
               "fillet_radius": 0.188,
               "taper": 0.0015,
               "necking_region":0.375,
               "element_size": 0.01,
               "mesh_method":3, 
               "grip_contact_length":1}

astme8_model = RoundUniaxialTensionModel(sierra_material, **geo_params)            
astme8_model.add_boundary_condition_data(tension_data)       

from site_matcal.sandia.computing_platforms import is_sandia_cluster, get_sandia_computing_platform
from site_matcal.sandia.tests.utilities import MATCAL_WCID

cores_per_node = 24
if is_sandia_cluster():
    platform = get_sandia_computing_platform()
    cores_per_node = platform.processors_per_node

astme8_model.set_number_of_cores(cores_per_node)
if is_sandia_cluster():       
    astme8_model.run_in_queue(MATCAL_WCID, 1)
    astme8_model.continue_when_simulation_fails()
astme8_model.set_allowable_load_drop_factor(0.45)
astme8_model.set_name("ASTME8_tension_model")

X_calibrated = calibrated_params.pop("X")
rate_model.add_constants(ref_strain_rate=1e-5, X=X_calibrated)
astme8_model.add_constants(ref_strain_rate=1e-5)

rate_objective = Objective("yield")
astme8_objective = CurveBasedInterpolatedObjective("engineering_strain", "engineering_stress")

#%%
# We can now setup a :class:`~matcal.core.parameter_studies.LaplaceStudy` 
# and add the evaluation sets of interest. The uncertain parameters are 
# :math:`Y_0`, :math:`A`, :math:`b` and :math:`C`; the rate model multiplier
# :math:`X` stays at its calibrated value. We estimate the measurement noise
# from the residuals with
# :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`.
#
# The study pairs repeat :math:`j` of the tension data with repeat :math:`j`
# of each rate state as one realization. The tension and rate tests are
# different specimens, so this pairing is a modeling assumption.
laplace = LaplaceStudy(Y_0, A, b, C)
laplace.add_evaluation_set(astme8_model, astme8_objective, down_selected_data)
laplace.add_evaluation_set(rate_model, rate_objective, laplace_rate_data)
laplace.set_core_limit(112)
laplace.set_estimate_noise()
cal_dir = "laplace_study"
laplace.set_working_directory(cal_dir, remove_existing=True)

#%%
# We set the parameter center to the calibrated parameter values 
# and launch the study. 
laplace.set_parameter_center(**calibrated_params)
laplace_results = laplace.launch()
print("Estimated noise standard deviation (psi):",
      laplace_results.estimated_noise_standard_deviation)
print("Initial covariance estimate:\n", laplace_results.estimated_parameter_covariance)
print("Calibrated covariance estimate:\n", laplace_results.fitted_parameter_covariance)
fitted_covariance = laplace_results.fitted_parameter_covariance
standard_deviations = np.sqrt(np.diag(fitted_covariance))
print("Parameter order:", laplace_results.parameter_order)
print("Standard deviations:", standard_deviations)
print("Correlation matrix:\n",
      fitted_covariance/np.outer(standard_deviations, standard_deviations))
matcal_save("laplace_study_covariance.joblib", fitted_covariance)

#%%
# The noise estimate is the scatter of the residuals that the parameter
# sensitivities cannot explain. It includes model form error outside the span
# of the sensitivities, so it is an upper bound on the measurement noise.
#
# The calibrated variances of :math:`A`, :math:`b` and :math:`C` are about
# 10 % smaller than those of the initial estimate, while the variance of
# :math:`Y_0` is nearly unchanged. A reduction of this size is expected: the
# initial estimate uses the sample covariance of the 8 repeats, while the fit
# maximizes a likelihood that corresponds to the population covariance, which
# is smaller by about :math:`(n_r - 1)/n_r = 7/8` when the noise is small
# compared with the parameter scatter. That factor is only approximate when
# the noise is not small, so the individual variances change by different
# amounts. See the covariance fit in :ref:`Uncertainty Quantification:Uncertainty Quantification`.
#
# The correlation matrix shows that :math:`A` and :math:`b` are almost
# perfectly anticorrelated. The tension data determine the hardening curve,
# which a larger saturation stress :math:`A` with a smaller rate :math:`b`
# can reproduce nearly as well as the reverse, so only a combination of the
# two is well determined. Their individual relative standard deviations are
# therefore larger than those of :math:`Y_0` and :math:`C`, but samples from the joint distribution still produce consistent
# hardening curves, as the push-forward in
# :ref:`advanced_examples/304L_viscoplastic_calibration/plot_304L_g_uq_validation:304L stainless steel viscoplastic uncertainty quantification validation`
# shows. Similarly, :math:`Y_0` and :math:`C` are strongly anticorrelated:
# the tension tests are all at one strain rate, where a higher rate
# sensitivity :math:`C` can be offset by a lower reference yield stress
# :math:`Y_0`, and only the few rate test points separate the two.


#%%
# Next, we plot the parameter distribution given by the study: the mean and
# fitted covariance define a multivariate normal distribution. The diagonal
# shows the exact normal distribution of each parameter. Below it, the
# ellipses are the one, two and three standard deviation contours of the
# exact normal distribution of each pair of parameters.
def plot_multivariate_normal(mean, covariance, names, number_of_points=200):
    mean = np.asarray(mean)
    covariance = np.asarray(covariance)
    deviations = np.sqrt(np.diag(covariance))
    size = len(names)
    figure, axes = plt.subplots(size, size, figsize=(2.2*size, 2.2*size),
                                constrained_layout=True)
    ranges = [np.linspace(m - 4*s, m + 4*s, number_of_points)
              for m, s in zip(mean, deviations)]
    for row in range(size):
        for column in range(size):
            axis = axes[row, column]
            if column > row:
                axis.set_visible(False)
                continue
            if row == column:
                values = ranges[row]
                density = (np.exp(-0.5*((values - mean[row])/deviations[row])**2)
                           / (deviations[row]*np.sqrt(2*np.pi)))
                axis.plot(values, density, color="tab:blue")
                axis.set_yticks([])
            else:
                indices = [column, row]
                pair_covariance = covariance[np.ix_(indices, indices)]
                x_grid, y_grid = np.meshgrid(ranges[column], ranges[row])
                offsets = np.stack([x_grid - mean[column], y_grid - mean[row]], axis=-1)
                inverse = np.linalg.inv(pair_covariance)
                squared_distance = np.einsum("...i,ij,...j->...", offsets, inverse,
                                             offsets)
                axis.contour(x_grid, y_grid, squared_distance, levels=[1, 4, 9],
                             colors="tab:blue", linestyles=["-", "--", ":"])
                axis.plot(mean[column], mean[row], "k+")
            if row == size - 1:
                axis.set_xlabel(names[column])
            if column == 0 and row > 0:
                axis.set_ylabel(names[row])
    return figure


plot_multivariate_normal(laplace_results.mean.to_list(), fitted_covariance,
                         laplace_results.parameter_order)
plt.show()

# sphinx_gallery_thumbnail_number = 3
