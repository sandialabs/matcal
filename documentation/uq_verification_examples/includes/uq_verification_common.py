"""
Shared problem definitions, studies and reference posteriors for the
uncertainty quantification verification examples.

These helpers are specific to the verification examples. They are not
intended as templates for user MatCal input files.
"""

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from matcal import (
    ClassicLaplaceStudy,
    CurveBasedInterpolatedObjective,
    DataCollection,
    DramBayesianCalibrationStudy,
    LaplaceStudy,
    NoiseWeightingConstant,
    Parameter,
    ParameterCollection,
    ParameterStudy,
    PythonModel,
    ReturnPassedDataConditioner,
    ScipyLeastSquaresStudy,
    convert_dictionary_to_data,
    matcal_load,
)
from matcal.dakota.dakota_constants import MATCAL_MCMC_CHAIN_FILE

PARAMETER_NAMES = ("a", "b")
LINEAR_X = np.linspace(0.0, 1.0, 20)
NONLINEAR_X = np.linspace(0.1, 1.0, 6)
EMBEDDED_X = np.linspace(0.0, 1.0, 50)
DRAM_LIBRARIES = ("queso", "muq")


def linear_model(a: float, b: float) -> dict:
    """Return the linear model ``y = a x + b`` on the linear example grid."""
    return {"x": LINEAR_X, "y": a * LINEAR_X + b}


def nonlinear_model(a: float, b: float) -> dict:
    """Return the saturating model ``y = a (1 - exp(-b x))``."""
    return {"x": NONLINEAR_X, "y": a * (1.0 - np.exp(-b * NONLINEAR_X))}


def embedded_linear_model(a: float, b: float) -> dict:
    """Return the linear model ``y = a x + b`` on the embedded example grid."""
    return {"x": EMBEDDED_X, "y": a * EMBEDDED_X + b}


@dataclass(frozen=True)
class PosteriorProblem:
    """A two-parameter calibration problem with known additive noise."""

    name: str
    model_function: Callable[..., dict]
    true_parameters: dict
    bounds: dict
    noise_standard_deviation: float
    seed: int

    @property
    def number_of_points(self) -> int:
        """Number of data points returned by the model."""
        return len(self.model_function(**self.true_parameters)["x"])


LINEAR_PROBLEM = PosteriorProblem(
    name="linear",
    model_function=linear_model,
    true_parameters={"a": 2.0, "b": 1.0},
    bounds={"a": (0.0, 4.0), "b": (-1.0, 3.0)},
    noise_standard_deviation=0.05,
    seed=2026,
)

NONLINEAR_PROBLEM = PosteriorProblem(
    name="nonlinear",
    model_function=nonlinear_model,
    true_parameters={"a": 2.0, "b": 1.0},
    bounds={"a": (0.5, 10.0), "b": (0.1, 5.0)},
    noise_standard_deviation=0.05,
    seed=2026,
)


@dataclass
class GaussianPosterior:
    """A multivariate normal posterior approximation."""

    mean: np.ndarray
    covariance: np.ndarray

    def sample(self, number_of_samples: int, seed: int) -> np.ndarray:
        """Draw samples with one row per sample and one column per parameter."""
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.mean, self.covariance, number_of_samples)


def make_noisy_data(problem: PosteriorProblem):
    """Evaluate the problem's model at the true parameters and add noise.

    :param problem: the calibration problem.
    :return: the synthetic data set.
    """
    rng = np.random.default_rng(problem.seed)
    values = problem.model_function(**problem.true_parameters)
    noise = rng.normal(0.0, problem.noise_standard_deviation, len(values["y"]))
    return convert_dictionary_to_data({"x": values["x"], "y": values["y"] + noise})


def make_parameter_collection(
    problem: PosteriorProblem, center: dict, distribution: str = "continuous_design"
) -> ParameterCollection:
    """Create the two problem parameters, valued at ``center``."""
    parameters = [
        Parameter(name, *problem.bounds[name], center[name], distribution=distribution)
        for name in PARAMETER_NAMES
    ]
    return ParameterCollection(problem.name, *parameters)


def make_likelihood_objective(problem: PosteriorProblem):
    """Create an objective whose weighted residuals are ``(m - y) / sigma``.

    Bayesian calibration studies send these weighted residuals to Dakota,
    which treats their sum of squares as ``-2`` times the log likelihood.
    """
    objective = CurveBasedInterpolatedObjective("x", "y")
    objective.set_field_weights(
        NoiseWeightingConstant(y=problem.noise_standard_deviation)
    )
    return objective


def add_likelihood_evaluation_set(study, problem: PosteriorProblem, data) -> None:
    """Add the problem's model, likelihood objective and data to a study."""
    study.add_evaluation_set(
        PythonModel(problem.model_function),
        make_likelihood_objective(problem),
        data,
        data_conditioner_class=ReturnPassedDataConditioner,
    )


def noise_normalized_residuals(
    problem: PosteriorProblem, data, parameters: dict
) -> np.ndarray:
    """Return the residuals ``(m - y) / sigma``."""
    prediction = problem.model_function(**parameters)["y"]
    return (prediction - data["y"]) / problem.noise_standard_deviation


def check_residuals_are_noise_normalized(
    problem: PosteriorProblem, data, parameters: dict
) -> None:
    """Confirm the weighted residuals equal ``(m - y) / sigma``.

    These are the residuals a Bayesian calibration study sends to Dakota,
    so this guards the assumption that Dakota's likelihood is the same as
    the one used for the grid reference posterior.

    :raises RuntimeError: if the residuals differ.
    """
    study = ParameterStudy(make_parameter_collection(problem, parameters))
    add_likelihood_evaluation_set(study, problem, data)
    study.add_parameter_evaluation(**parameters)
    study.set_results_storage_options(weighted_conditioned=True)
    study.set_working_directory(
        f"{problem.name}_likelihood_check", remove_existing=True
    )
    study.run_in_serial()
    results = study.launch()
    history = results.objective_history[results.evaluation_sets[0]]
    weighted_residuals = history.weighted_conditioned_residuals[0]
    matcal_residuals = next(iter(weighted_residuals.values()))[0]["y"]
    expected = noise_normalized_residuals(problem, data, parameters)
    if not np.allclose(matcal_residuals, expected, rtol=1e-8, atol=1e-12):
        raise RuntimeError(
            "MatCal's weighted residuals are not (m - y) / sigma; the Dakota "
            "likelihood would not match the reference posterior."
        )


def calibrate(problem: PosteriorProblem, data) -> dict:
    """Find the least-squares (maximum likelihood) parameters."""
    study = ScipyLeastSquaresStudy(
        make_parameter_collection(problem, problem.true_parameters)
    )
    add_likelihood_evaluation_set(study, problem, data)
    study.set_working_directory(f"{problem.name}_calibration", remove_existing=True)
    study.run_in_serial()
    return study.launch().best.to_dict()


def run_classic_laplace(
    problem: PosteriorProblem, data, center: dict
) -> GaussianPosterior:
    """Run a classic Laplace study at ``center`` and return its Gaussian."""
    study = ClassicLaplaceStudy(make_parameter_collection(problem, center))
    add_likelihood_evaluation_set(study, problem, data)
    study.set_parameter_center(**center)
    study.set_step_size(1e-5)
    study.set_working_directory(f"{problem.name}_classic_laplace", remove_existing=True)
    study.run_in_serial()
    results = study.launch()
    mean = np.array(results.mean.to_list())
    return GaussianPosterior(mean, np.array(results.estimated_parameter_covariance))


def analytic_linear_posterior(problem: PosteriorProblem, data) -> GaussianPosterior:
    """Return the exact posterior of a linear model with a flat prior."""
    design = np.column_stack([data["x"], np.ones_like(data["x"])])
    precision = design.T @ design / problem.noise_standard_deviation**2
    mean = np.linalg.solve(design.T @ design, design.T @ data["y"])
    return GaussianPosterior(mean, np.linalg.inv(precision))


def limits_around(
    gaussian: GaussianPosterior, bounds: dict, number_of_deviations: float = 10.0
) -> dict:
    """Return grid limits spanning a Gaussian, clipped to the bounds."""
    deviations = np.sqrt(np.diag(gaussian.covariance))
    return {
        name: (
            max(bounds[name][0], mean - number_of_deviations * deviation),
            min(bounds[name][1], mean + number_of_deviations * deviation),
        )
        for name, mean, deviation in zip(PARAMETER_NAMES, gaussian.mean, deviations)
    }


def rescale_to_known_noise(
    gaussian: GaussianPosterior, problem: PosteriorProblem, data, center: dict
) -> GaussianPosterior:
    """Rescale a classic Laplace covariance from its noise estimate to sigma.

    :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` scales its
    covariance by the variance of the residuals at the center. This
    replaces that estimate with the known noise variance.
    """
    residuals = problem.model_function(**center)["y"] - data["y"]
    factor = problem.noise_standard_deviation**2 / np.var(residuals)
    return GaussianPosterior(gaussian.mean, gaussian.covariance * factor)


def dakota_is_available() -> bool:
    """Return True if the Dakota Python interface can be imported here."""
    try:
        importlib.import_module("dakota.environment")
    except (ImportError, OSError):
        return False
    return True


def format_proposal_covariance(covariance: np.ndarray) -> str:
    """Format a full matrix for Dakota's ``proposal_covariance`` keyword."""
    values = " ".join(f"{value:.12e}" for value in np.ravel(covariance))
    return f"values {values} matrix"


@dataclass
class DramRun:
    """The chain and cost of one DRAM Bayesian calibration."""

    chain: np.ndarray
    number_of_samples: int
    number_of_burn_in_samples: int
    number_of_evaluations: int


def run_dram(
    problem: PosteriorProblem,
    data,
    center: dict,
    proposal_covariance: np.ndarray,
    library: str,
    number_of_samples: int = 20000,
    number_of_burn_in_samples: int = 2000,
) -> DramRun:
    """Run a DRAM Bayesian calibration.

    :return: the chain, with one row per retained sample and one column per
        parameter in ``PARAMETER_NAMES`` order, and the sampling cost.
    """
    parameters = make_parameter_collection(problem, center, "uniform_uncertain")
    study = DramBayesianCalibrationStudy(parameters, library=library)
    add_likelihood_evaluation_set(study, problem, data)
    study.set_proposal_covariance(format_proposal_covariance(proposal_covariance))
    study.set_number_of_samples(number_of_samples)
    study.set_number_of_burnin_samples(number_of_burn_in_samples)
    study.set_random_seed(problem.seed)
    # The posterior comes from Dakota's chain file, so per-evaluation history
    # is not needed; minimal storage keeps the per-batch results save small.
    study.set_results_storage_options(minimal=True)
    working_directory = f"{problem.name}_{library}_dram"
    study.set_working_directory(working_directory, remove_existing=True)
    study.run_in_serial()
    results = study.launch()
    chain = matcal_load(os.path.join(working_directory, MATCAL_MCMC_CHAIN_FILE))
    return DramRun(
        chain=np.column_stack([chain[name] for name in PARAMETER_NAMES]),
        number_of_samples=number_of_samples,
        number_of_burn_in_samples=number_of_burn_in_samples,
        number_of_evaluations=results.number_of_evaluations,
    )


def run_available_dram_studies(
    problem: PosteriorProblem, data, center: dict, proposal_covariance: np.ndarray
) -> dict:
    """Run QUESO and MUQ DRAM if Dakota is available.

    :return: :class:`DramRun` results keyed by library name; empty if Dakota
        is unavailable.
    """
    if not dakota_is_available():
        print("WARNING: Dakota is not available; skipping the DRAM studies.")
        return {}
    return {
        library: run_dram(problem, data, center, proposal_covariance, library)
        for library in DRAM_LIBRARIES
    }


@dataclass
class GridPosterior:
    """A posterior evaluated on a tensor grid over the prior bounds."""

    a_values: np.ndarray
    b_values: np.ndarray
    probability: np.ndarray

    def marginal(self, index: int) -> tuple:
        """Return the grid values and probabilities of one parameter."""
        values = self.a_values if index == 0 else self.b_values
        return values, self.probability.sum(axis=1 - index)

    @property
    def mean(self) -> np.ndarray:
        return np.array([np.sum(v * p) for v, p in map(self.marginal, (0, 1))])

    @property
    def covariance(self) -> np.ndarray:
        a_grid, b_grid = np.meshgrid(self.a_values, self.b_values, indexing="ij")
        deviations = np.stack([a_grid - self.mean[0], b_grid - self.mean[1]])
        return np.einsum("ixy,jxy,xy->ij", deviations, deviations, self.probability)


def compute_grid_posterior(
    problem: PosteriorProblem, data, number_of_grid_points: int = 600, limits=None
) -> GridPosterior:
    """Evaluate the flat-prior posterior on a tensor grid.

    :param limits: grid limits keyed by parameter name. The default is the
        parameter bounds; narrower limits must still contain essentially
        all of the posterior mass.
    """
    limits = problem.bounds if limits is None else limits
    a_values = np.linspace(*limits["a"], number_of_grid_points)
    b_values = np.linspace(*limits["b"], number_of_grid_points)
    a_grid, b_grid = np.meshgrid(a_values, b_values, indexing="ij")
    prediction = problem.model_function(a=a_grid[..., None], b=b_grid[..., None])["y"]
    residuals = (prediction - data["y"]) / problem.noise_standard_deviation
    log_posterior = -0.5 * np.sum(residuals**2, axis=-1)
    probability = np.exp(log_posterior - log_posterior.max())
    return GridPosterior(a_values, b_values, probability / probability.sum())


def draw_parameter_scatter(
    mean: np.ndarray, covariance: np.ndarray, number_of_repeats: int, seed: int
) -> np.ndarray:
    """Draw specimen parameters from a multivariate normal population."""
    return np.random.default_rng(seed).multivariate_normal(
        mean, covariance, number_of_repeats
    )


def make_repeat_data(thetas: np.ndarray, noise_standard_deviation: float, seed: int):
    """Create one noisy embedded-model data set per parameter draw."""
    rng = np.random.default_rng(seed)
    data_sets = []
    for a, b in thetas:
        values = embedded_linear_model(a, b)
        noise = rng.normal(0.0, noise_standard_deviation, len(values["y"]))
        data_sets.append(
            convert_dictionary_to_data({"x": values["x"], "y": values["y"] + noise})
        )
    return DataCollection("repeats", *data_sets)


def run_embedded_laplace(
    data, center: np.ndarray, bounds: dict, noise_standard_deviation=None
):
    """Run an embedded Laplace study on the repeat data.

    :param noise_standard_deviation: the known noise level, or None to
        estimate it from the residuals.
    :return: the study results.
    """
    parameters = [
        Parameter(name, *bounds[name], value)
        for name, value in zip(PARAMETER_NAMES, center)
    ]
    study = LaplaceStudy(*parameters)
    objective = CurveBasedInterpolatedObjective("x", "y")
    study.add_evaluation_set(
        PythonModel(embedded_linear_model),
        objective,
        data,
        data_conditioner_class=ReturnPassedDataConditioner,
    )
    study.set_parameter_center(**dict(zip(PARAMETER_NAMES, center)))
    _set_noise(study, noise_standard_deviation)
    label = "estimated" if noise_standard_deviation is None else "known"
    study.set_working_directory(f"embedded_laplace_{label}_noise", remove_existing=True)
    study.run_in_serial()
    return study.launch()


def _set_noise(study: LaplaceStudy, noise_standard_deviation) -> None:
    if noise_standard_deviation is None:
        study.set_estimate_noise()
    else:
        study.set_noise_estimate(noise_standard_deviation)
