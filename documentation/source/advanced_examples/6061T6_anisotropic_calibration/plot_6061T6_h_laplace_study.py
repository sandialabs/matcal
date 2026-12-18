"""
6061T6 aluminum calibration uncertainty quantification
------------------------------------------------------
In this example, we will use MatCal's :class:`~matcal.core.parameter_studies.LaplaceStudy`
to estimate the parameter uncertainty for the calibration. 

This uncertainty quantification study differs from 
the one in :ref:`advanced_examples/304L_viscoplastic_calibration/plot_304L_f_tension_laplace_study_cluster:304L stainless steel viscoplastic calibration uncertainty quantification`
because many of the parameters are directly correlated to other parameters in the 
model. Specifically, the temperature and anisotropy parameters are 
multipliers of the yield stress and Voce hardening parameters. As a result,
we attribute all parameter variability to
the yield stress and Voce hardening parameters alone, and hold the anisotropy
ratios and temperature parameters at their calibrated values.

We do not treat the anisotropy ratios as uncertain for three reasons:

#. They are relative multipliers fitted to the mean response in each
   direction, and the specimen-to-specimen scatter in each direction is
   mostly a scatter in the overall strength and hardening.
#. The embedded Laplace method treats repeat :math:`j` of every test
   direction as one realization, although specimens from different
   directions are different specimens, and it pads directions with fewer
   tests with zero residuals. With 8 to 9 tension tests per direction and 5
   to 6 top hat tests per orientation pair, these repeats cannot support
   the cross-direction covariances of eight parameters.
#. The finite difference stencil would grow from 7 to 17 evaluations of
   both models.

As a consequence, every test direction has the same relative scatter in
the push-forward predictions. Direction-specific variability would require
a separate study per direction or data resampling, as described in
:ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_i_uq_validation_parameter_study:6061T6 aluminum uncertainty quantification validation`.

We want the uncertainty 
in these three parameters to account for all uncertainty in the room temperature experiments, 
so we include both room temperature models in the uncertainty study. 

.. note::
    The embedded Laplace method, its assumptions and its verification are
    described in :ref:`Uncertainty Quantification:Uncertainty Quantification`.

.. note::
    Useful Documentation links:

    #. :ref:`UniaxialTensionModels:Uniaxial Tension Models`
    #. :ref:`TopHatShearModel:Top Hat Shear Model`
    #. :class:`~matcal.core.parameter_studies.LaplaceStudy`
            
To begin, we import the tools we need for this study.
"""

from matcal import *
from site_matcal.sandia.computing_platforms import is_sandia_cluster, get_sandia_computing_platform
from site_matcal.sandia.tests.utilities import MATCAL_WCID

import copy

import numpy as np
import matplotlib.pyplot as plt

plt.rc('text', usetex=True)
plt.rc('font', family='serif')
plt.rc('font', size=12)
figsize = (4,3)

#%%
# Next, we import the data and remove
# any uncalibrated data from the 
# :class:`~matcal.core.data.DataCollection` objects.
# We do this in place of weighting, because zeros in the residuals 
# can cause scaling and conditioning issues in the linear algebra
# required for the study.
tension_data_collection = BatchDataImporter("aluminum_6061_data/" 
                                              "uniaxial_tension/processed_data/"
                                              "cleaned_[CANM]*.csv",).batch

#%%
# For the room temperature tension data, 
# we remove data in the elastic region and in regions of unloading 
# to match what was included in the objective for the calibration.
down_selected_tension_data = DataCollection("down selected data")
for state in tension_data_collection.keys():
    for index, data in enumerate(tension_data_collection[state]):
        stresses = data["engineering_stress"]
        strains = data["engineering_strain"]    
        peak_index = np.argmax(stresses)
        peak_strain = strains[peak_index]
        peak_stress = stresses[peak_index]
        data_to_keep = (((strains>peak_strain) & (stresses > 0.89*peak_stress)) | 
                        (strains>0.005) & (strains < peak_strain))
        down_selected_tension_data.add(data[data_to_keep])

down_selected_tension_data = scale_data_collection(down_selected_tension_data, 
                                                   "engineering_stress", 1000)
down_selected_tension_data.remove_field("time")

# %%
# With the down-selected tension data created, 
# we create the :class:`~matcal.sierra.models.RoundUniaxialTensionModel`
# as we did in :ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_c_anisotropy_calibration_cluster:6061T6 aluminum calibration with anisotropic yield`, 
# and add the :class:`~matcal.core.data.DataCollection` that we created
# as the model boundary condition data.   
material_filename = "hill_plasticity_temperature_dependent.inc"
material_model = "hill_plasticity"
material_name = "ductile_failure_6061T6"
sierra_material = Material(material_name, material_filename, material_model)

gauge_radius = 0.125
element_size = gauge_radius/8
geo_params = {"extensometer_length": 1.0,
              "gauge_length": 1.25,
              "gauge_radius": gauge_radius,
              "grip_radius": 0.25,
              "total_length": 4,
              "fillet_radius": 0.188,
              "taper": 0.0015,
              "necking_region":0.375,
              "element_size": element_size,
              "mesh_method":3,
              "grip_contact_length":1}

tension_model = RoundUniaxialTensionModel(sierra_material, **geo_params)            
tension_model.set_name("tension_model")
tension_model.add_boundary_condition_data(down_selected_tension_data)
tension_model.set_allowable_load_drop_factor(0.70)
tension_model.set_boundary_condition_scale_factor(1.5)

if is_sandia_cluster():
  tension_model.run_in_queue(MATCAL_WCID, 1)
  tension_model.continue_when_simulation_fails()
  platform = get_sandia_computing_platform()
  num_cores = platform.get_processors_per_node()
else:
  num_cores = 8
tension_model.set_number_of_cores(num_cores)

#%%
# Similarly, we import the top hat data and 
# down select the data of interest for the residuals.
top_hat_data_collection = BatchDataImporter("aluminum_6061_data/" 
                                              "top_hat_shear/processed_data/cleaned_*.csv").batch
for state, state_data_list in top_hat_data_collection.items():
    for index, data in enumerate(state_data_list):
        max_load_arg = np.argmax(data["load"])
        # This slicing procedure removes the data after peak load 
        # and before displacements of 0.005".
        data = data[data["time"] < data["time"][max_load_arg]]
        data = data[data["displacement"] > 0.005]
        # This one removes the data after a displacement of 0.02"
        # and reassigns the modified data to the 
        # DataCollection
        top_hat_data_collection[state][index] = data[data["displacement"] < 0.02]
top_hat_data_collection.remove_field("time")

#%%
# With the data prepared, 
# we can build the model as we did 
# in the previous example :ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_c_anisotropy_calibration_cluster:6061T6 aluminum calibration with anisotropic yield`.
top_hat_geo_params = {"total_height":1.25,
        "base_height":0.75,
        "trapezoid_angle": 10.0,
        "top_width": 0.417*2,
        "base_width": 1.625, 
        "base_bottom_height": (0.75-0.425),
        "thickness":0.375, 
        "external_radius": 0.05,
        "internal_radius": 0.05,
        "hole_height": 0.3,
        "lower_radius_center_width":0.390*2,
        "localization_region_scale":0.0,
        "element_size":0.005, 
        "numsplits":1}

top_hat_model = TopHatShearModel(sierra_material, **top_hat_geo_params)
top_hat_model.set_name('top_hat_shear')
top_hat_model.add_constants(temperature=530)

#%%
# Next, we set its allowable load drop factor 
# and provide boundary condition data. 
top_hat_model.set_allowable_load_drop_factor(0.05)
top_hat_model.add_boundary_condition_data(top_hat_data_collection)

#%%
# Lastly, we setup the platform information 
# for running the model. 
top_hat_model.set_number_of_cores(num_cores*2)
if is_sandia_cluster():
  top_hat_model.run_in_queue(MATCAL_WCID, 1)
  top_hat_model.continue_when_simulation_fails()

#%%
# We now create the objectives for the 
# calibration. 
# Both models are compared to the data 
# using a :class:`~matcal.core.objective.CurveBasedInterpolatedObjective`. 
# The tension specimen is calibrated to the engineering stress/strain data
# and the top hat specimen is calibrated to the load-displacement data.
tension_objective = CurveBasedInterpolatedObjective("engineering_strain", "engineering_stress")
tension_objective.set_name("engineering_stress_strain_obj")
top_hat_objective = CurveBasedInterpolatedObjective("displacement", "load")
top_hat_objective.set_name("load_displacement_obj")

#%%
# We now create our parameters for the
# study. The study parameters are the ``yield_stress``, ``hardening`` and 
# ``b`` parameters from 
# :ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_c_anisotropy_calibration_cluster:6061T6 aluminum calibration with anisotropic yield` with 
# their current value set to their calibration values.
RT_calibrated_params = matcal_load("anisotropy_parameters.serialized")
yield_stress = Parameter("yield_stress", 15, 50, 
        RT_calibrated_params.pop("yield_stress"))
hardening = Parameter("hardening", 0, 60, 
        RT_calibrated_params.pop("hardening"))
b = Parameter("b", 10, 40,
        RT_calibrated_params.pop("b"))
#%%
# To simplify setting up the laplace study, 
# we put all the parameters in a :class:`~matcal.core.parameters.ParameterCollection`.
pc = ParameterCollection("uncertain_params", yield_stress, hardening, b)


#%%
# The anisotropy parameters and temperature dependence parameters from 
# :ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_f_temperature_dependent_calibration_cluster:6061T6 aluminum temperature dependent calibration`
# will be added as model constants because they are 
# being treated as deterministic and are still required for the models.        
# They are added for the two models for this study.
high_temp_calibrated_params = matcal_load("temperature_dependent_parameters.serialized")
tension_model.add_constants(**high_temp_calibrated_params,
                            **RT_calibrated_params)
top_hat_model.add_constants(**high_temp_calibrated_params,
                            **RT_calibrated_params)

#%%
# Now we can create our laplace study
# and add our two evaluation sets. 
laplace_study = LaplaceStudy(pc)
laplace_study.set_parameter_center(**pc.get_current_value_dict())
laplace_study.set_working_directory("laplace_study", remove_existing=True)
laplace_study.set_core_limit(250)
laplace_study.add_evaluation_set(tension_model, tension_objective, down_selected_tension_data)
laplace_study.add_evaluation_set(top_hat_model, top_hat_objective, top_hat_data_collection)

#%%
# Laplace study specific options include 
# :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_step_size` to 
# set the finite difference step size and 
# :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_noise_estimate`
# for setting the estimated amount of noise in the data. 
# We set the finite difference step size to one order of magnitude less than  
# the default. Results are likely sensitive to 
# this value for practical problems, and re-running the study 
# with different values may be required.
laplace_study.set_step_size(1e-4)
#%%
# We estimate the measurement noise from the residuals with
# :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`. The
# residuals are in the units of the data, psi for the tension data and
# pounds for the top hat data. A value given with
# :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_noise_estimate`
# must be in these units, and one noise level applies to both data sets. The
# tension residuals are larger and more numerous, so they dominate the
# estimate.
laplace_study.set_estimate_noise()
results = laplace_study.launch()
print("Estimated noise standard deviation:",
      results.estimated_noise_standard_deviation)

#%%
# After the study completes, there are two results of concern:
#
# #. The estimated parameter covariance, calculated directly from the
#    covariance of the repeat residuals and the gradients of the residuals
#    with respect to the parameters.
# #. The fitted parameter covariance, the covariance that maximizes the
#    likelihood of the repeat residuals for the linearized model, starting
#    from the estimated covariance. See :ref:`Uncertainty Quantification:Embedded Laplace approximation`.
#
# We print both of these values below and save the results to be used in the next 
# step of this example.
print("Initial covariance estimate:\n", results.estimated_parameter_covariance)
print("Calibrated covariance estimate:\n", results.fitted_parameter_covariance)
matcal_save("laplace_study_results.joblib", results)

#%%
# The noise estimate is the scatter of the residuals that the parameter
# sensitivities cannot explain. It includes model form error outside the
# span of the sensitivities, so it is an upper bound on the measurement noise.
# To see how much the result depends on it, we recompute the covariances
# with no noise using
# :meth:`~matcal.core.parameter_studies.LaplaceStudy.update_laplace_estimate`,
# which reuses the model evaluations. The update changes the results object
# in place, so we copy the first results before updating.
results = copy.deepcopy(results)
results_no_noise = copy.deepcopy(laplace_study.update_laplace_estimate(0.0))
estimated_deviations = np.sqrt(np.diag(results.fitted_parameter_covariance))
no_noise_deviations = np.sqrt(np.diag(results_no_noise.fitted_parameter_covariance))
print("Standard deviations with the estimated noise:", estimated_deviations)
print("Standard deviations with no noise:", no_noise_deviations)

#%%
# For these data, the parameter scatter explains most of the variation in
# the repeats, so the covariance depends only weakly on the noise level: the
# standard deviations with no noise are 6 % to 10 % larger.
#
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


plot_multivariate_normal(results.mean.to_list(), results.fitted_parameter_covariance,
                         results.parameter_order)
plt.show()

#%%
# The relative standard deviations and the correlations summarize the
# estimated specimen-to-specimen variability.
fitted_covariance = results.fitted_parameter_covariance
print("Relative standard deviations:",
      estimated_deviations/np.array(results.mean.to_list()))
print("Correlation matrix:\n",
      fitted_covariance/np.outer(estimated_deviations, estimated_deviations))

#%%
# The yield stress varies least, about one percent, while the hardening
# parameters vary by about 5 % and 10 % and are negatively correlated: a larger
# saturation stress with a slower saturation rate produces a similar
# hardening curve. Whether this variability represents the test data is
# checked in :ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_i_uq_validation_parameter_study:6061T6 aluminum uncertainty quantification validation`.
