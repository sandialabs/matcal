"""
Objectives and the fit routine for the
:class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`.

The repeat residuals at the parameter center are ``R_k = m(theta_c) - y_k``.
With residual changes ``d(theta) = m(theta) - m(theta_c)`` from a forward model:

- **Embedded error**: each repeat comes from its own parameter draw,
  ``y_k = m(theta_k) + eta`` with ``theta_k ~ q`` and noise ``eta ~ N(0, s^2 I)``,
  so ``-R_k = d(theta_k) + eta``. The pushforward of ``q`` is approximated by a
  normal distribution with the sample mean and covariance of ``d`` over the
  draws, and the objective is the average log likelihood of the repeats. For a
  linear model and a normal family with its mean at the center, this is the
  :class:`~matcal.core.parameter_studies.LaplaceStudy` covariance fit objective.
- **Bayesian posterior**: all repeats share one parameter value with
  ``r_k(theta) = R_k + d(theta)`` and ``r_k ~ N(0, s^2 I)``. The objective is the
  evidence lower bound,
  ``E_q[log p(y | theta) + log p(theta)] + H[q]``.

Both are evaluated on fixed standard normal draws, so for the linear and
quadratic forward models the fit is deterministic and gradient based.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

from matcal.core.logger import initialize_matcal_logger
from matcal.core.variational_families import VariationalFamily
from matcal.core.variational_forward_models import ResidualForwardModel

logger = initialize_matcal_logger(__name__)

LogPrior = Callable[[np.ndarray], np.ndarray]


class ObjectiveType(Enum):
    """What the variational family approximates."""

    EMBEDDED_ERROR = "embedded_error"
    BAYESIAN_POSTERIOR = "bayesian_posterior"


class VariationalObjective(Protocol):
    """Interface of an objective to maximize over the family variables."""

    def evaluate(
        self,
        parameter_samples: np.ndarray,
        residual_changes: np.ndarray,
        entropy: float,
    ) -> float:
        """Return the objective for samples of the family."""


def _check_noise_variance_is_positive(noise_variance: float) -> None:
    if noise_variance <= 0:
        raise ValueError(
            "The variational inference objectives need a positive noise "
            "variance. Use set_noise_estimate with a positive value or "
            "set_estimate_noise."
        )


def flat_log_prior(parameter_samples: np.ndarray) -> np.ndarray:
    """Return zero for every sample: a flat prior. For the uniform and beta
    families, whose samples stay within the parameter bounds, this equals a
    uniform prior on the bounds."""
    return np.zeros(len(parameter_samples))


class EmbeddedErrorObjective:
    """Average log likelihood of the repeats under the moment-matched normal
    pushforward of the family.

    :param center_residuals: residuals at the center, n_repeats x n_residuals.
    :param noise_variance: the measurement noise variance, which must be
        positive.
    :raises ValueError: if the noise variance is not positive.
    """

    def __init__(self, center_residuals: np.ndarray, noise_variance: float):
        _check_noise_variance_is_positive(noise_variance)
        self._observations = -np.atleast_2d(center_residuals)
        self._noise_variance = noise_variance

    def evaluate(
        self,
        parameter_samples: np.ndarray,
        residual_changes: np.ndarray,
        entropy: float,
    ) -> float:
        mean = np.mean(residual_changes, axis=0)
        factor = (residual_changes - mean).T / np.sqrt(len(residual_changes) - 1)
        return _average_normal_log_likelihood(
            self._observations - mean, factor, self._noise_variance
        )

    def __repr__(self) -> str:
        return (
            f"EmbeddedErrorObjective(shape={self._observations.shape}, "
            f"noise_variance={self._noise_variance})"
        )


def _average_normal_log_likelihood(
    deviations: np.ndarray, factor: np.ndarray, noise_variance: float
) -> float:
    """Return the average log density of the rows of ``deviations`` under
    ``N(0, noise_variance I + factor factor.T)``, using the thin SVD of the
    factor so the cost grows linearly with the number of residuals."""
    number_of_residuals = deviations.shape[1]
    left_vectors, singular_values, _ = np.linalg.svd(factor, full_matrices=False)
    variances = singular_values**2
    log_determinant = np.sum(np.log(noise_variance + variances)) + (
        number_of_residuals - len(variances)
    ) * np.log(noise_variance)
    projections = deviations @ left_vectors
    shrinkage = variances / (noise_variance * (noise_variance + variances))
    squared_norms = np.sum(deviations**2, axis=1) / noise_variance - np.sum(
        projections**2 * shrinkage, axis=1
    )
    return float(
        -0.5
        * (
            number_of_residuals * np.log(2 * np.pi)
            + log_determinant
            + np.mean(squared_norms)
        )
    )


class BayesianPosteriorObjective:
    """Evidence lower bound for a Gaussian noise likelihood.

    :param center_residuals: residuals at the center, n_repeats x n_residuals.
    :param noise_variance: the measurement noise variance, which must be
        positive.
    :param log_prior: callable returning the log prior density of each row of a
        parameter sample array.
    :raises ValueError: if the noise variance is not positive.
    """

    def __init__(
        self,
        center_residuals: np.ndarray,
        noise_variance: float,
        log_prior: LogPrior = flat_log_prior,
    ):
        _check_noise_variance_is_positive(noise_variance)
        self._center_residuals = np.atleast_2d(center_residuals)
        self._noise_variance = noise_variance
        self._log_prior = log_prior

    def evaluate(
        self,
        parameter_samples: np.ndarray,
        residual_changes: np.ndarray,
        entropy: float,
    ) -> float:
        expected_log_likelihood = np.mean(self._log_likelihoods(residual_changes))
        expected_log_prior = np.mean(self._log_prior(parameter_samples))
        return float(expected_log_likelihood + expected_log_prior + entropy)

    def _log_likelihoods(self, residual_changes: np.ndarray) -> np.ndarray:
        residuals = (
            self._center_residuals[np.newaxis, :, :]
            + residual_changes[:, np.newaxis, :]
        )
        sum_of_squares = np.sum(residuals**2, axis=(1, 2))
        number_of_values = self._center_residuals.size
        normalization = number_of_values * np.log(2 * np.pi * self._noise_variance)
        return -0.5 * (sum_of_squares / self._noise_variance + normalization)

    def __repr__(self) -> str:
        return (
            f"BayesianPosteriorObjective(shape={self._center_residuals.shape}, "
            f"noise_variance={self._noise_variance})"
        )


@dataclass
class VariationalFit:
    """Result of fitting a variational family."""

    variables: np.ndarray
    objective_value: float
    success: bool
    message: str
    number_of_iterations: int


_REJECTED_OBJECTIVE = 1.0e300


class _NegativeObjective:
    """The negative objective as a function of the family variables, for
    minimization. Candidates with a non-finite objective or a failed linear
    algebra step get a large finite value."""

    def __init__(
        self,
        family: VariationalFamily,
        objective: VariationalObjective,
        forward_model: ResidualForwardModel,
        standard_normal_draws: np.ndarray,
    ):
        self._family = family
        self._objective = objective
        self._forward_model = forward_model
        self._draws = standard_normal_draws

    def __call__(self, variables: np.ndarray) -> float:
        try:
            value = self._evaluate(variables)
        except np.linalg.LinAlgError:
            return _REJECTED_OBJECTIVE
        return -value if np.isfinite(value) else _REJECTED_OBJECTIVE

    def _evaluate(self, variables: np.ndarray) -> float:
        samples = self._family.sample(variables, self._draws)
        changes = self._forward_model.residual_changes(samples)
        return self._objective.evaluate(
            samples, changes, self._family.entropy(variables)
        )


def fit_variational_family(
    family: VariationalFamily,
    objective: VariationalObjective,
    forward_model: ResidualForwardModel,
    initial_variables: np.ndarray,
    standard_normal_draws: np.ndarray,
    method: str,
    maximum_iterations: int,
) -> VariationalFit:
    """Maximize the objective over the family variables.

    :param family: the variational family.
    :param objective: the objective to maximize.
    :param forward_model: the model giving residual changes at samples.
    :param initial_variables: the starting family variables.
    :param standard_normal_draws: fixed draws, n_samples x n_parameters.
    :param method: the :func:`scipy.optimize.minimize` method.
    :param maximum_iterations: the optimizer iteration limit.
    :return: the fitted variables and optimizer information.
    """
    negative_objective = _NegativeObjective(
        family, objective, forward_model, standard_normal_draws
    )
    result = minimize(
        negative_objective,
        initial_variables,
        method=method,
        options={"maxiter": maximum_iterations},
    )
    logger.info(f"Variational fit finished: {result.message}")
    return VariationalFit(
        variables=result.x,
        objective_value=float(-result.fun),
        success=bool(result.success),
        message=str(result.message),
        number_of_iterations=int(result.nit),
    )
