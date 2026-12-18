r"""
Bayesian Calibration Template: Saturating Hardening Model
=========================================================

This template calibrates a plasticity model with Bayesian calibration and
validates its posterior predictions. Copy it as the starting point of a new
study, then replace the synthetic data with your data import and the Python
model with your model. Bayesian calibration needs many thousands of model
evaluations, so use it with inexpensive models or surrogates (see
:ref:`Surrogates:Surrogates`).

The workflow is:

#. Calibrate the model with a least squares study.
#. Run a :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` at the
   calibrated parameters to obtain a proposal covariance for the sampler.
#. Sample the posterior with
   :func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`.
#. Check the chain and evaluate the model for chain samples to obtain
   posterior predictions of the validation data.

The model is uniaxial elastic-plastic response with Voce hardening,

.. math::

   \sigma = Y + A\left(1 - \exp\left(-n \varepsilon_p\right)\right) ,

with a fixed elastic modulus. The synthetic test of one specimen goes to
20 % strain, but only the data up to 4 % strain are used for calibration.
Before the hardening saturates, the data constrain the initial hardening
rate :math:`A n` better than :math:`A` and :math:`n` separately, so the
posterior of :math:`A` and :math:`n` is correlated and skewed. The rest of
the test validates the extrapolation of the posterior.

This example requires Dakota.
"""

# sphinx_gallery_thumbnail_number = 2

###############################################################################
# Imports and Voce model for one specimen
# ---------------------------------------
# The model function takes the calibration parameters and the state
# parameter ``max_strain`` as keyword arguments and returns the fields used by
# the objective.

import os

import matplotlib.pyplot as plt
import numpy as np

from matcal import (
    ClassicLaplaceStudy,
    CurveBasedInterpolatedObjective,
    DramBayesianCalibrationStudy,
    NoiseWeightingConstant,
    Parameter,
    ParameterCollection,
    ParameterStudy,
    PythonModel,
    ScipyLeastSquaresStudy,
    State,
    convert_dictionary_to_data,
    matcal_load,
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
# Single specimen data
# --------------------
# Replace this section with your data import. The measurement noise
# standard deviation should come from knowledge of the test system or from
# the high-frequency scatter of the data about a smooth fit.

calibration_state = State("calibration", max_strain=0.04)
validation_state = State("validation", max_strain=0.20)
measurement_noise = 5.0

rng = np.random.default_rng(1202)
test_strain = np.linspace(0.0, validation_state["max_strain"], 250)
test_stress = voce_stress(test_strain, 250.0, 500.0, 15.0)
test_stress += rng.normal(0.0, measurement_noise, len(test_strain))

in_calibration = test_strain <= calibration_state["max_strain"]
calibration_data = convert_dictionary_to_data(
    {"strain": test_strain[in_calibration], "stress": test_stress[in_calibration]}
)
calibration_data.set_state(calibration_state)
validation_data = convert_dictionary_to_data(
    {"strain": test_strain, "stress": test_stress}
)
validation_data.set_state(validation_state)

###############################################################################
# Parameters, prior and likelihood
# --------------------------------
# The prior of a Bayesian calibration is uniform between the parameter
# bounds, so choose bounds that contain the whole posterior. The objective
# is weighted by the measurement noise so that the likelihood is correct.

model = PythonModel(voce_tension_model)
model.set_name("voce_tension")
objective = CurveBasedInterpolatedObjective("strain", "stress")
objective.set_field_weights(NoiseWeightingConstant(stress=measurement_noise))


def make_parameters(values, distribution="continuous_design"):
    return ParameterCollection(
        "voce",
        Parameter("Y", 150.0, 350.0, values["Y"], distribution=distribution),
        Parameter("A", 100.0, 1500.0, values["A"], distribution=distribution),
        Parameter("n", 2.0, 60.0, values["n"], distribution=distribution),
    )


###############################################################################
# Calibration and Laplace proposal covariance
# -------------------------------------------

calibration = ScipyLeastSquaresStudy(
    make_parameters({"Y": 240.0, "A": 450.0, "n": 12.0})
)
calibration.add_evaluation_set(model, objective, calibration_data)
calibration.set_working_directory("calibration", remove_existing=True)
calibrated_parameters = calibration.launch().best.to_dict()
print("Calibrated parameters:", calibrated_parameters)

laplace = ClassicLaplaceStudy(make_parameters(calibrated_parameters))
laplace.add_evaluation_set(model, objective, calibration_data)
laplace.set_parameter_center(**calibrated_parameters)
laplace.set_working_directory("laplace", remove_existing=True)
laplace_results = laplace.launch()
proposal_covariance = np.array(laplace_results.estimated_parameter_covariance)
print("Laplace covariance:\n", proposal_covariance)

###############################################################################
# DRAM Bayesian calibration of one specimen
# -----------------------------------------
# The number of samples includes the burn-in samples. These values are
# deliberately small to keep the example short, and the resulting chain is
# not converged, as the checks below show. For a real study, increase them
# until the effective sample size of every parameter is at least several
# hundred and the two halves of the chain agree; the verification examples
# used 20,000 samples. The posterior statistics come from the chain file, so
# minimal results storage keeps the evaluation history small.

number_of_samples = 6000
number_of_burn_in_samples = 1000

bayes = DramBayesianCalibrationStudy(
    make_parameters(calibrated_parameters, "uniform_uncertain")
)
bayes.add_evaluation_set(model, objective, calibration_data)
proposal_values = " ".join(f"{value:.10e}" for value in proposal_covariance.ravel())
bayes.set_proposal_covariance(f"values {proposal_values} matrix")
bayes.set_number_of_samples(number_of_samples)
bayes.set_number_of_burnin_samples(number_of_burn_in_samples)
bayes.set_random_seed(4321)
bayes.set_results_storage_options(minimal=True)
bayes.set_working_directory("bayes", remove_existing=True)
bayes_results = bayes.launch()

for name in ("Y", "A", "n"):
    print(
        f"{name}: MAP {bayes_results.outcome[f'MAP:{name}']:.4g}, "
        f"mean {bayes_results.outcome[f'mean:{name}']:.4g}, "
        f"standard deviation {bayes_results.outcome[f'stddev:{name}']:.4g}"
    )

###############################################################################
# Check the chain
# ---------------
# MatCal saves the chain samples to ``matcal_mcmc_chain.joblib`` in the
# study's working directory. Three checks indicate whether the chain is long
# enough: the trace of each parameter should look like stationary noise, the
# two halves of the chain should give similar statistics, and the effective
# sample size (ESS), the number of independent samples the correlated chain
# is worth, should be at least several hundred.


def effective_sample_size(values):
    """Estimate the ESS with Geyer's initial positive sequence."""
    deviations = np.asarray(values) - np.mean(values)
    number_of_samples = len(deviations)
    spectrum = np.fft.rfft(deviations, 2 * number_of_samples)
    autocovariance = np.fft.irfft(spectrum * np.conj(spectrum))[:number_of_samples]
    autocorrelation = autocovariance / autocovariance[0]
    paired = number_of_samples // 2 * 2
    pair_sums = autocorrelation[0:paired:2] + autocorrelation[1:paired:2]
    non_positive = np.flatnonzero(pair_sums <= 0.0)
    number_of_pairs = non_positive[0] if len(non_positive) else len(pair_sums)
    autocorrelation_time = -1.0 + 2.0 * np.sum(pair_sums[:number_of_pairs])
    return number_of_samples / max(autocorrelation_time, 1.0)


chain = matcal_load(os.path.join("bayes", "matcal_mcmc_chain.joblib"))
chain = np.column_stack([chain[name] for name in ("Y", "A", "n")])
half = len(chain) // 2
print("First half mean:", chain[:half].mean(axis=0))
print("Second half mean:", chain[half:].mean(axis=0))
print("Effective sample size:", [round(effective_sample_size(c)) for c in chain.T])

figure, axes = plt.subplots(3, 1, figsize=(7, 6), sharex=True)
for axis, name, values in zip(axes, ("Y", "A", "n"), chain.T):
    axis.plot(values, linewidth=0.5)
    axis.set_ylabel(name)
axes[-1].set_xlabel("chain sample")
figure.tight_layout()

###############################################################################
# For this short chain the traces of :math:`A` and :math:`n` show long
# plateaus and jumps, the halves of the chain differ by a noticeable
# fraction of a standard deviation, and the effective sample sizes are small.
# The chain is therefore not converged: its statistics are indicative only,
# and a real study would need a longer chain.

###############################################################################
# The joint samples of :math:`A` and :math:`n` show the curved, skewed
# posterior that a Gaussian approximation would miss.

figure, axis = plt.subplots(figsize=(5, 4))
axis.scatter(chain[:, 1], chain[:, 2], s=2, alpha=0.3)
axis.set_xlabel("A")
axis.set_ylabel("n")
figure.tight_layout()

###############################################################################
# Posterior predictive validation
# -------------------------------
# A thinned set of chain samples is evaluated for the full test. The band is
# the central 95 % of these predictions widened by 1.96 noise standard
# deviations, so it should contain at least about 95 % of the validation
# data if the posterior and the model are adequate. The validation points
# all come from one specimen and are strongly correlated, so the fraction is
# a rough indication. The width and position of the band matter as much:
# a band far wider than the data scatter, or one the data only touch at an
# edge, shows that the calibration data constrain the extrapolation poorly.

thinned_chain = chain[:: max(1, len(chain) // 200)]
push_forward = ParameterStudy(make_parameters(calibrated_parameters))
push_forward.add_evaluation_set(model, objective, validation_data)
for Y, A, n in thinned_chain:
    push_forward.add_parameter_evaluation(Y=Y, A=A, n=n)
push_forward.set_working_directory("push_forward", remove_existing=True)
push_forward_results = push_forward.launch()

predictions = push_forward_results.simulation_history[model.name][validation_state]
predicted_stress = np.array([prediction["stress"] for prediction in predictions])
strain = predictions[0]["strain"]
lower, upper = np.percentile(predicted_stress, [2.5, 97.5], axis=0)
lower = lower - 1.96 * measurement_noise
upper = upper + 1.96 * measurement_noise

beyond_calibration = ~in_calibration
band_lower = np.interp(test_strain, strain, lower)
band_upper = np.interp(test_strain, strain, upper)
inside = (test_stress >= band_lower) & (test_stress <= band_upper)
print(
    "Fraction of validation data beyond the calibration strain inside the "
    f"95 % prediction band: {np.mean(inside[beyond_calibration]):.3f}"
)

figure, axis = plt.subplots(figsize=(7, 5))
axis.fill_between(
    strain, lower, upper, color="tab:orange", alpha=0.3, label="95 % prediction band"
)
axis.plot(
    test_strain[in_calibration],
    test_stress[in_calibration],
    ".",
    color="tab:blue",
    markersize=3,
    label="calibration data",
)
axis.plot(
    test_strain[beyond_calibration],
    test_stress[beyond_calibration],
    ".",
    color="0.4",
    markersize=3,
    label="validation data",
)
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
plt.show()
