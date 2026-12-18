"""
304L stainless steel viscoplastic uncertainty quantification validation
------------------------------------------------------------------------
In this example, we will use MatCal's :class:`~matcal.core.parameter_studies.ParameterStudy`
to validate the estimated parameter uncertainty for the calibration. 
We do this by generating samples from the fitted covariance from 
:ref:`advanced_examples/304L_viscoplastic_calibration/plot_304L_f_tension_laplace_study_cluster:304L stainless steel viscoplastic calibration uncertainty quantification` and 
running the calibrated models with these samples. Then the 
model results are compared to the data to see how well the sampled parameter 
sets allow the models to represent the data uncertainty. 

.. note::
    Useful Documentation links:

    #. :ref:`UniaxialTensionModels:Uniaxial Tension Models`
    #. :class:`~matcal.core.models.PythonModel`
    #. :func:`~matcal.core.parameter_studies.sample_multivariate_normal`

To begin, we reuse the data import, model preparation 
and objective specification for the tension model and rate 
models from :ref:`advanced_examples/304L_viscoplastic_calibration/plot_304L_f_tension_laplace_study_cluster:304L stainless steel viscoplastic calibration uncertainty quantification`.    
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
tension_data = scale_data_collection(tension_data, "engineering_stress", 1000)
tension_data.remove_field("time")

down_selected_data = DataCollection("down selected data")
for state in tension_data.keys():
   for index, data in enumerate(tension_data[state]):
      down_selected_data.add(data[(data["engineering_stress"] > 36000) &
                                  (data["engineering_strain"] < 0.75)])

rate_data_collection = matcal_load("rate_data.joblib")
rate_data_collection = scale_data_collection(rate_data_collection, "yield", 1000)

calibrated_params = matcal_load("voce_calibration_results.serialized")

#%%
# The push-forward study only evaluates the models at the sampled parameters,
# so its parameter bounds do not need to match the calibration bounds. We use
# wide, physically admissible bounds so that every sample from the Gaussian
# parameter distribution can be evaluated.
Y_0 = Parameter("Y_0", 1, 200, calibrated_params["Y_0"])
A = Parameter("A", 0, 2000, calibrated_params["A"])
b = Parameter("b", 1e-3, 50, calibrated_params["b"])
C = Parameter("C", -10, 0, calibrated_params["C"])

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
# With the models, data, and objectives created, 
# we import the :class:`~matcal.core.parameter_studies.LaplaceStudy` results from the previous step.
laplace_covariance = matcal_load("laplace_study_covariance.joblib")

#%%
# Next, we can sample
# the calculated parameter distribution using 
# :func:`~matcal.core.parameter_studies.sample_multivariate_normal` and evaluate 
# the parameter uncertainty as desired. 
num_samples = 100
parameter_names = ["Y_0", "A", "b", "C"]
mean = [calibrated_params[name] for name in parameter_names]
uncertain_param_sets = sample_multivariate_normal(num_samples, 
                                                  mean,
                                                  laplace_covariance, 
                                                  12345, 
                                                  parameter_names)

#%%
# We save the parameter samples to be used or plotted later.
matcal_save("laplace_uq_validation_results.joblib", uncertain_param_sets)

#%%
# Now we set up a study so we can 
# visualize the results by pushing the samples back through the models.
# We do so using a MatCal :class:`~matcal.core.parameter_studies.ParameterStudy`.
param_study = ParameterStudy(Y_0, A, b, C)
param_study.add_evaluation_set(astme8_model, astme8_objective, tension_data)
param_study.add_evaluation_set(rate_model, rate_objective, rate_data_collection)
param_study.set_core_limit(250)
sampling_dir = "UQ_sampling_study"
param_study.set_working_directory(sampling_dir, remove_existing=True)

#%%
# Next, we add a parameter evaluation for each sample. A sample can only be
# skipped if it lies outside the wide bounds above, for example a negative
# :math:`b`, which is physically inadmissible. The number of skipped samples
# is reported.
skipped_samples = 0
for sample_index in range(num_samples):
    sample = {name: uncertain_param_sets[name][sample_index]
              for name in parameter_names}
    try:
        param_study.add_parameter_evaluation(**sample)
    except ValueError:
        skipped_samples += 1
        print(f"Skipping physically inadmissible sample {sample}.")
print(f"Evaluating {num_samples - skipped_samples} of {num_samples} samples.")

#%%
# Next, we launch the study.
param_study_results = param_study.launch()
astme_results = param_study_results.simulation_history[astme8_model.name]
rate_results = param_study_results.simulation_history[rate_model.name]

#%%
# We summarize the push-forward predictions by their mean and the curves two
# standard deviations above and below it, computed point by point and drawn
# on top of the data. The tension curves end
# at different strains, so they are first interpolated to a common strain
# grid that ends where the shortest curve ends. The band represents the
# parameter uncertainty only; the estimated measurement noise is reported by
# the Laplace study. We also report the fraction of the calibration data,
# the down-selected data used in the Laplace study, inside the band; the
# plots show all of the data.
def interpolate_to_common_grid(simulations, independent, dependent,
                               number_of_points=200):
    grid_end = min(np.max(simulation[independent]) for simulation in simulations)
    grid = np.linspace(0.0, grid_end, number_of_points)
    values = np.array([np.interp(grid, simulation[independent], simulation[dependent])
                       for simulation in simulations])
    return grid, values


def plot_mean_and_two_sigma_band(data, simulations, independent, dependent,
                                 xlabel, ylabel):
    bands = {}
    for state in simulations:
        grid, values = interpolate_to_common_grid(simulations[state], independent,
                                                  dependent)
        mean, deviation = values.mean(axis=0), values.std(axis=0)
        bands[state] = (grid, mean, deviation)
        plt.figure(constrained_layout=True, figsize=figsize)
        for index, state_data in enumerate(data[state]):
            plt.plot(state_data[independent], state_data[dependent], color="#bdbdbd",
                     zorder=1, label="data" if index == 0 else None)
        plt.fill_between(grid, mean - 2*deviation, mean + 2*deviation,
                         color="tab:blue", alpha=0.2, linewidth=0, zorder=2)
        plt.plot(grid, mean, color="tab:blue", zorder=3, label="model mean")
        plt.plot(grid, mean + 2*deviation, color="tab:blue", linestyle="--",
                 zorder=3, label=r"model mean $\pm 2\sigma$")
        plt.plot(grid, mean - 2*deviation, color="tab:blue", linestyle="--", zorder=3)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.legend()
    return bands


def report_band_coverage(data, bands, independent, dependent):
    for state, (grid, mean, deviation) in bands.items():
        inside = []
        beyond_grid = 0
        for state_data in data[state]:
            in_grid = state_data[independent] <= grid[-1]
            beyond_grid += int(np.sum(~in_grid))
            x_values = state_data[independent][in_grid]
            lower = np.interp(x_values, grid, mean - 2*deviation)
            upper = np.interp(x_values, grid, mean + 2*deviation)
            y_values = state_data[dependent][in_grid]
            inside.append((y_values >= lower) & (y_values <= upper))
        print(f"{state.name}: fraction of calibration data inside the band = "
              f"{np.mean(np.concatenate(inside)):.3f} ({beyond_grid} points beyond "
              "the end of the shortest simulation are not counted)")


tension_bands = plot_mean_and_two_sigma_band(tension_data, astme_results,
                                             "engineering_strain",
                                             "engineering_stress",
                                             "engineering strain",
                                             "engineering stress (psi)")
report_band_coverage(down_selected_data, tension_bands, "engineering_strain",
                     "engineering_stress")

#%%
# For the rate model, each state is a single yield stress, so we plot the
# mean and two standard deviations of the predictions at each rate as an
# error bar over the measured yield stresses.
plt.figure(constrained_layout=True, figsize=figsize)
inside = []
for index, state in enumerate(rate_results):
    predictions = np.array([result["yield"][0] for result in rate_results[state]])
    mean, deviation = predictions.mean(), predictions.std()
    measured = np.array([data["yield"][0] for data in rate_data_collection[state]])
    inside.append(np.abs(measured - mean) <= 2*deviation)
    plt.semilogx(np.full(len(measured), state["rate"]), measured, "o", color="#bdbdbd",
                 zorder=1, label="experiments" if index == 0 else None)
    plt.errorbar(state["rate"], mean, yerr=2*deviation, fmt="s", color="tab:blue",
                 capsize=4, zorder=3,
                 label=r"model mean $\pm 2\sigma$" if index == 0 else None)
plt.xscale("log")
plt.xlabel("engineering strain rate (1/s)")
plt.ylabel("yield stress (psi)")
plt.legend()
print(f"Fraction of rate data inside the band = {np.mean(np.concatenate(inside)):.3f}")

#%%
# The printed fractions summarize how well the parameter distribution
# represents the data. The tension band follows the data through peak load.
# It departs from the data near the end of the tests: the model has no
# failure, so its curves continue after the specimens fail, and the band
# widens there because the samples begin to neck and lose load at different
# strains.
#
# The rate model mean follows the trend of the measured yield stresses. At
# the three high rates the two standard deviation bars, which come mostly
# from the uncertainty in the rate sensitivity :math:`C`, cover most of the
# scatter of the data. At the two low rates they are much narrower than the
# scatter. The comparison uses all rate tests, including those not used in
# the Laplace study. The embedded Laplace study weights every residual
# equally, and each tension repeat contributes hundreds of residuals while
# each rate repeat contributes one yield stress per rate. The estimated
# covariance therefore mainly represents the specimen-to-specimen
# variability of the tension tests, not the larger scatter of the low-rate
# tests. Representing the rate scatter would require a separate uncertainty
# study for the rate parameters or additional uncertain parameters that only
# affect the rate response.
