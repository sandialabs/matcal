r"""
Embedded Laplace Template: Specimen Variability in Tension
==========================================================

This template quantifies the specimen-to-specimen variability of a plasticity
model from repeat tension tests and validates it on new specimens. Copy it as
the starting point of a new study, then replace the synthetic data with your
data import and the Python model with your model.

The workflow is:

#. Calibrate the model to all calibration repeats with a least squares
   study.
#. Run a :class:`~matcal.core.parameter_studies.LaplaceStudy` at the
   calibrated parameters. It estimates the measurement noise and the
   covariance of the parameters across specimens.
#. Sample the parameter distribution and evaluate the model for the
   validation test with a :class:`~matcal.core.parameter_studies.ParameterStudy`.
#. Compare the 95 % prediction band with validation data that were not used
   in the calibration.

The model is uniaxial elastic-plastic response with Voce hardening,

.. math::

   \sigma = Y + A\left(1 - \exp\left(-n \varepsilon_p\right)\right) ,

with a fixed elastic modulus. The calibration repeats are 12 specimens
loaded to 10 % strain. The validation repeats are 8 different specimens
loaded to 20 % strain, so the validation also tests the extrapolation
beyond the calibration strain.
"""

# sphinx_gallery_thumbnail_number = 1

###############################################################################
# Imports and Voce model for the repeat tests
# -------------------------------------------
# The model function takes the calibration parameters and the state
# parameter ``max_strain`` as keyword arguments and returns the fields used by
# the objective. Replace it with your own model, for example a SIERRA
# standard model.

import matplotlib.pyplot as plt
import numpy as np

from matcal import (
    CurveBasedInterpolatedObjective,
    DataCollection,
    LaplaceStudy,
    Parameter,
    ParameterCollection,
    ParameterStudy,
    PythonModel,
    ScipyLeastSquaresStudy,
    State,
    convert_dictionary_to_data,
    sample_multivariate_normal,
)

ELASTIC_MODULUS = 200.0e3
NUMBER_OF_POINTS = 100


def voce_stress(strain, Y, A, n):
    """Return the uniaxial stress for a strain history with Voce hardening."""
    plastic_strain = np.zeros_like(strain)
    for _ in range(50):
        flow_stress = Y + A * (1.0 - np.exp(-n * plastic_strain))
        plastic_strain = np.maximum(strain - flow_stress / ELASTIC_MODULUS, 0.0)
    flow_stress = Y + A * (1.0 - np.exp(-n * plastic_strain))
    return np.minimum(ELASTIC_MODULUS * strain, flow_stress)


def voce_tension_model(Y, A, n, max_strain):
    strain = np.linspace(0.0, max_strain, NUMBER_OF_POINTS)
    return {"strain": strain, "stress": voce_stress(strain, Y, A, n)}


###############################################################################
# Repeat tension data
# -------------------
# Replace this section with your data import, for example with
# :class:`~matcal.core.data_importer.BatchDataImporter`. Each test condition is
# a :class:`~matcal.core.state.State`. Here each synthetic specimen has its
# own parameters drawn from a known population, plus measurement noise.

calibration_state = State("calibration", max_strain=0.10)
validation_state = State("validation", max_strain=0.20)

true_mean = {"Y": 250.0, "A": 500.0, "n": 15.0}
true_covariance = np.array([[100.0, 60.0, 0.0], [60.0, 900.0, -9.0], [0.0, -9.0, 2.25]])
measurement_noise = 2.0
rng = np.random.default_rng(20261202)


def make_specimen_data(state, number_of_specimens):
    specimen_parameters = rng.multivariate_normal(
        list(true_mean.values()), true_covariance, number_of_specimens
    )
    data_sets = []
    for Y, A, n in specimen_parameters:
        values = voce_tension_model(Y, A, n, state["max_strain"])
        values["stress"] += rng.normal(0.0, measurement_noise, NUMBER_OF_POINTS)
        data = convert_dictionary_to_data(values)
        data.set_state(state)
        data_sets.append(data)
    return DataCollection(f"{state.name} data", *data_sets)


calibration_data = make_specimen_data(calibration_state, 12)
validation_data = make_specimen_data(validation_state, 8)

###############################################################################
# Parameters and objective for the repeat tests
# ---------------------------------------------
# The bounds must be wide enough to contain the calibrated parameters, the
# Laplace finite-difference stencil and most of the parameter distribution.

Y = Parameter("Y", 150.0, 350.0, 240.0)
A = Parameter("A", 200.0, 800.0, 450.0)
n = Parameter("n", 5.0, 30.0, 12.0)
parameters = ParameterCollection("voce", Y, A, n)

model = PythonModel(voce_tension_model)
model.set_name("voce_tension")
objective = CurveBasedInterpolatedObjective("strain", "stress")

###############################################################################
# Calibrate to all calibration repeats
# ------------------------------------
# The embedded Laplace method needs the least squares parameters of all
# repeats together as its center.

calibration = ScipyLeastSquaresStudy(parameters)
calibration.add_evaluation_set(model, objective, calibration_data)
calibration.set_working_directory("calibration", remove_existing=True)
calibration_results = calibration.launch()
calibrated_parameters = calibration_results.best.to_dict()
print("Calibrated parameters:", calibrated_parameters)

###############################################################################
# Embedded Laplace study
# ----------------------
# The Laplace study uses the raw residuals in data units, so data
# conditioning and objective weights do not affect its covariance. It needs
# more repeats than parameters, and every data set should have the same
# number of repeats, because the study pads data sets with fewer repeats
# with zero residuals. The noise is estimated from the residuals here; if
# the measurement noise is known, use ``set_noise_estimate`` instead.

laplace = LaplaceStudy(parameters)
laplace.add_evaluation_set(model, objective, calibration_data)
laplace.set_parameter_center(**calibrated_parameters)
laplace.set_estimate_noise()
laplace.set_working_directory("laplace", remove_existing=True)
laplace_results = laplace.launch()

# The fitted covariance is None if the covariance fit failed; fall back to
# the linear algebra estimate in that case.
parameter_covariance = laplace_results.fitted_parameter_covariance
if parameter_covariance is None:
    parameter_covariance = laplace_results.estimated_parameter_covariance
print(
    "Estimated noise standard deviation:",
    laplace_results.estimated_noise_standard_deviation,
)
print("Parameter order:", laplace_results.parameter_order)
print("Fitted parameter covariance:\n", parameter_covariance)

###############################################################################
# For this synthetic example, the estimate can be compared with the
# population used to generate the specimens. With only 12 specimens, the
# standard deviations are expected to agree to within roughly 20 %, and the
# weaker correlations are not well determined.

estimated_deviations = np.sqrt(np.diag(parameter_covariance))
true_deviations = np.sqrt(np.diag(true_covariance))
for name, estimated, true in zip(
    laplace_results.parameter_order, estimated_deviations, true_deviations
):
    print(
        f"{name}: estimated standard deviation {estimated:.3g}, "
        f"population {true:.3g}"
    )

###############################################################################
# Push the distribution forward to the validation test
# ----------------------------------------------------
# Samples from the Gaussian are not limited to the parameter bounds, so
# samples outside the bounds are discarded before they are evaluated.

samples = sample_multivariate_normal(
    200,
    laplace_results.mean.to_list(),
    parameter_covariance,
    seed=1234,
    param_names=laplace_results.parameter_order,
)


def within_bounds(sample_index):
    return all(
        parameters[name].get_lower_bound()
        <= values[sample_index]
        <= parameters[name].get_upper_bound()
        for name, values in samples.items()
    )


kept_indices = [index for index in range(200) if within_bounds(index)]
print(f"Evaluating {len(kept_indices)} of 200 samples within the bounds.")

push_forward = ParameterStudy(parameters)
push_forward.add_evaluation_set(model, objective, validation_data)
for index in kept_indices:
    push_forward.add_parameter_evaluation(
        **{name: values[index] for name, values in samples.items()}
    )
push_forward.set_working_directory("push_forward", remove_existing=True)
push_forward_results = push_forward.launch()

predictions = push_forward_results.simulation_history[model.name][validation_state]
predicted_stress = np.array([prediction["stress"] for prediction in predictions])
strain = predictions[0]["strain"]

###############################################################################
# Validation against new specimens
# --------------------------------
# The band below is the central 95 % of the push-forward predictions,
# widened by 1.96 estimated noise standard deviations. Adding the two
# contributions this way is conservative, so if the parameter distribution is
# representative the band should contain at least about 95 % of the
# validation data. A much smaller fraction indicates that the distribution
# is too narrow or that the model cannot represent the validation test.
# Points beyond the calibration strain test the extrapolation of the model.
# The points of one specimen are strongly correlated, so the fraction is an
# indication over 8 specimens, not over hundreds of independent points.

noise = laplace_results.estimated_noise_standard_deviation
lower, upper = np.percentile(predicted_stress, [2.5, 97.5], axis=0)
lower = lower - 1.96 * noise
upper = upper + 1.96 * noise

inside = []
for data in validation_data[validation_state]:
    band_lower = np.interp(data["strain"], strain, lower)
    band_upper = np.interp(data["strain"], strain, upper)
    inside.append((data["stress"] >= band_lower) & (data["stress"] <= band_upper))
inside = np.concatenate(inside)
print(
    f"Fraction of validation data inside the 95 % prediction band: "
    f"{np.mean(inside):.3f}"
)

figure, axis = plt.subplots(figsize=(7, 5))
for data in calibration_data[calibration_state]:
    axis.plot(data["strain"], data["stress"], color="tab:blue", linewidth=0.8)
for data in validation_data[validation_state]:
    axis.plot(data["strain"], data["stress"], color="0.4", linewidth=0.8)
axis.fill_between(
    strain, lower, upper, color="tab:orange", alpha=0.3, label="95 % prediction band"
)
axis.plot([], [], color="tab:blue", label="calibration data")
axis.plot([], [], color="0.4", label="validation data")
axis.axvline(
    calibration_state["max_strain"],
    color="k",
    linestyle="--",
    linewidth=1,
    label="end of calibration data",
)
axis.set_xlabel("strain")
axis.set_ylabel("stress (MPa)")
axis.legend(loc="lower right")
figure.tight_layout()

###############################################################################
# A pair plot of the parameter samples shows their correlations.

sample_array = np.column_stack(
    [
        np.asarray(samples[name])[kept_indices]
        for name in laplace_results.parameter_order
    ]
)
figure, axes = plt.subplots(1, 3, figsize=(12, 4))
for axis, (row, column) in zip(axes, ((0, 1), (0, 2), (1, 2))):
    axis.scatter(sample_array[:, row], sample_array[:, column], s=4, alpha=0.5)
    axis.set_xlabel(laplace_results.parameter_order[row])
    axis.set_ylabel(laplace_results.parameter_order[column])
figure.tight_layout()
plt.show()
