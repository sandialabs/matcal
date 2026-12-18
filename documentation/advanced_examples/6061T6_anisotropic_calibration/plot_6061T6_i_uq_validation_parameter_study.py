"""
6061T6 aluminum uncertainty quantification validation
-----------------------------------------------------
In this example, we will use MatCal's :class:`~matcal.core.parameter_studies.ParameterStudy`
to validate the estimated parameter uncertainty for the calibration. 
We do this by generating samples from the fitted covariance from 
:ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_h_laplace_study:6061T6 aluminum calibration uncertainty quantification` and 
running the calibrated models with these samples. Then the 
model results are compared to the data to see how well the sampled parameter 
sets allow the models to represent the data uncertainty. 

.. note::
    Useful Documentation links:

    #. :ref:`UniaxialTensionModels:Uniaxial Tension Models`
    #. :ref:`TopHatShearModel:Top Hat Shear Model`
    #. :class:`~matcal.core.parameter_studies.ParameterStudy`
    #. :func:`~matcal.core.parameter_studies.sample_multivariate_normal`
            
To begin, we import the tools we need for this study and setup the 
data and model as we did in :ref:`advanced_examples/6061T6_anisotropic_calibration/plot_6061T6_c_anisotropy_calibration_cluster:6061T6 aluminum calibration with anisotropic yield`.
"""

from matcal import *
from site_matcal.sandia.computing_platforms import is_sandia_cluster, get_sandia_computing_platform
from site_matcal.sandia.tests.utilities import MATCAL_WCID

import numpy as np
import matplotlib.pyplot as plt

plt.rc('text', usetex=True)
plt.rc('font', family='serif')
plt.rc('font', size=12)
figsize = (4,3)

tension_data_collection = BatchDataImporter("aluminum_6061_data/" 
                                              "uniaxial_tension/processed_data/"
                                              "cleaned_[CANM]*.csv",).batch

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

top_hat_data_collection = BatchDataImporter("aluminum_6061_data/" 
                                              "top_hat_shear/processed_data/cleaned_*.csv").batch
for state, state_data_list in top_hat_data_collection.items():
    for index, data in enumerate(state_data_list):
        max_load_arg = np.argmax(data["load"])
        data = data[data["time"] < data["time"][max_load_arg]]
        data = data[data["displacement"] > 0.005]
        top_hat_data_collection[state][index] = data[data["displacement"] < 0.02]
top_hat_data_collection.remove_field("time")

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
top_hat_model.set_allowable_load_drop_factor(0.05)
top_hat_model.add_boundary_condition_data(top_hat_data_collection)
top_hat_model.set_number_of_cores(num_cores*2)
if is_sandia_cluster():
  top_hat_model.run_in_queue(MATCAL_WCID, 1)
  top_hat_model.continue_when_simulation_fails()

tension_objective = CurveBasedInterpolatedObjective("engineering_strain", "engineering_stress")
tension_objective.set_name("engineering_stress_strain_obj")
top_hat_objective = CurveBasedInterpolatedObjective("displacement", "load")
top_hat_objective.set_name("load_displacement_obj")

#%%
# The push-forward study only evaluates the models at the sampled
# parameters, so its parameter bounds do not need to match the calibration
# bounds. We use wide, physically admissible bounds so that every sample
# from the Gaussian parameter distribution can be evaluated. The anisotropy
# ratios stay at their calibrated values as model constants.
RT_calibrated_params = matcal_load("anisotropy_parameters.serialized")
yield_stress = Parameter("yield_stress", 1, 200, 
        RT_calibrated_params.pop("yield_stress"))
hardening = Parameter("hardening", 0, 500, 
        RT_calibrated_params.pop("hardening"))
b = Parameter("b", 1e-3, 500,
        RT_calibrated_params.pop("b"))

pc = ParameterCollection("uncertain_params", yield_stress, hardening, b)

high_temp_calibrated_params = matcal_load("temperature_dependent_parameters.serialized")
tension_model.add_constants(**high_temp_calibrated_params,
                            **RT_calibrated_params)
top_hat_model.add_constants(**high_temp_calibrated_params,
                            **RT_calibrated_params, temperature=530)

results = matcal_load("laplace_study_results.joblib")

#%%
# After importing laplace study results, we can 
# sample parameters sets from the estimated parameter
# uncertainties using :func:`~matcal.core.parameter_studies.sample_multivariate_normal`.
num_samples = 100
uncertain_parameter_sets = sample_multivariate_normal(num_samples, 
                                                      results.mean.to_list(),
                                                      results.fitted_parameter_covariance, 
                                                      seed=1234, 
                                                      param_names=pc.get_item_names())

#%%
# Now we set up a study so we can 
# visualize the results by pushing the samples back through the models.
# We do so using a MatCal :class:`~matcal.core.parameter_studies.ParameterStudy`.
param_study = ParameterStudy(pc)
param_study.add_evaluation_set(tension_model, tension_objective, down_selected_tension_data)
param_study.add_evaluation_set(top_hat_model, top_hat_objective, top_hat_data_collection)
param_study.set_core_limit(500)
param_study.set_working_directory("UQ_sampling_study", remove_existing=True)
params_to_evaluate = zip(uncertain_parameter_sets["yield_stress"],
                         uncertain_parameter_sets["hardening"],
                         uncertain_parameter_sets["b"])

#%%
# Next, we add a parameter evaluation for each sample. A sample can only be
# skipped if it lies outside the wide bounds above, for example a negative
# :math:`b`, which is physically inadmissible. The number of skipped samples
# is reported.
skipped_samples = 0
for y_eval, A_eval, b_eval in params_to_evaluate:
    sample = {"yield_stress": y_eval, "hardening": A_eval, "b": b_eval}
    try:
        param_study.add_parameter_evaluation(**sample)
    except ValueError:
        skipped_samples += 1
        print(f"Skipping physically inadmissible sample {sample}.")
print(f"Evaluating {num_samples - skipped_samples} of {num_samples} samples.")
if skipped_samples == num_samples:
    raise RuntimeError("No parameter samples are within the parameter bounds.")

#%%
# Next, we launch the study.
param_study_results = param_study.launch()

#%%
# We summarize the push-forward predictions by their mean and the curves two
# standard deviations above and below it, computed point by point for each
# test direction and drawn on top of the data.
# The simulated curves end at different values of the independent variable,
# so they are first interpolated to a common grid that ends where the
# shortest curve ends. The band represents the parameter uncertainty only.
# We also report the fraction of the calibration data, the down-selected
# data used in the Laplace study, inside the band.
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
        title = (f"direction {state['direction']}" if "direction" in state.params
                 else state.name)
        plt.title(title)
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


all_tension_data = scale_data_collection(tension_data_collection,
                                         "engineering_stress", 1000)
tension_simulations = param_study_results.simulation_history[tension_model.name]
tension_bands = plot_mean_and_two_sigma_band(all_tension_data, tension_simulations,
                                             "engineering_strain",
                                             "engineering_stress",
                                             "engineering strain",
                                             "engineering stress (psi)")
report_band_coverage(down_selected_tension_data, tension_bands,
                     "engineering_strain", "engineering_stress")

top_hat_simulations = param_study_results.simulation_history[top_hat_model.name]
top_hat_bands = plot_mean_and_two_sigma_band(top_hat_data_collection,
                                             top_hat_simulations,
                                             "displacement", "load",
                                             "displacement (in)", "load (lbf)")
report_band_coverage(top_hat_data_collection, top_hat_bands, "displacement", "load")

#%%
# The model mean follows the data in each direction, but the two standard
# deviation band covers only 39 % to 76 % of the calibration data,
# depending on the direction. The band is narrower than the scatter of the
# data, most visibly for the R33 tension tests and the R31 top hat tests,
# where some specimens differ systematically from the others. This is the
# expected consequence of treating only the yield stress and hardening
# parameters as uncertain: every direction receives the same relative
# scatter, while the data show direction-specific scatter. Outside the
# calibration windows the model also departs from the data because it has
# no failure model, so its tension curves continue after the specimens fail.
#
# If the parameter variability does not represent the data, a more
# expensive alternative is data resampling: calibrate the models to many
# random selections of the test data and use the population of calibrated
# parameter sets as the parameter distribution.
