"""
Variational families for the
:class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`.

Each family maps a vector of unconstrained optimization variables to a
distribution over the study parameters. Samples are drawn by transforming fixed
standard normal draws (the reparameterization trick), so for fixed draws the
optimization objective is a smooth, deterministic function of the variables.

- The normal family has a full (Cholesky factor) or diagonal covariance.
- The uniform and beta families have independent marginals on sub-intervals of
  (uniform) or on (beta) the parameter bounds. With full dependence the marginals
  are joined by a Gaussian copula with a fitted correlation matrix.

Variables are scaled by the parameter bound widths so the optimizer sees
quantities of order one for every parameter.
"""

from collections import OrderedDict
from enum import Enum
from typing import Protocol

import numpy as np
from scipy.special import betaincinv, expit, logit
from scipy.stats import beta as beta_distribution
from scipy.stats import norm


class Dependence(Enum):
    """Dependence between parameters in a variational family."""

    FULL = "full"
    DIAGONAL = "diagonal"


class VariationalFamily(Protocol):
    """Interface of a variational family over the study parameters."""

    number_of_variables: int

    def initial_variables(self, center: np.ndarray) -> np.ndarray:
        """Return variables for a distribution concentrated near the center."""

    def sample(
        self, variables: np.ndarray, standard_normal_draws: np.ndarray
    ) -> np.ndarray:
        """Return parameter samples, one row per row of the draws."""

    def entropy(self, variables: np.ndarray) -> float:
        """Return the differential entropy of the distribution."""

    def describe(self, variables: np.ndarray) -> OrderedDict:
        """Return the fitted distribution parameters for the study results."""


_PROBABILITY_CLIP = 1.0e-9


class _Bounds:
    """Lower and upper parameter bounds with their widths."""

    def __init__(self, lower: np.ndarray, upper: np.ndarray):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.width = self.upper - self.lower
        self.size = len(self.lower)

    def to_unit(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.lower) / self.width

    def __repr__(self) -> str:
        return f"_Bounds(lower={self.lower!r}, upper={self.upper!r})"


def _number_of_lower_triangle_entries(size: int, include_diagonal: bool) -> int:
    return size * (size + 1) // 2 if include_diagonal else size * (size - 1) // 2


def _fill_lower_triangle(
    values: np.ndarray, size: int, include_diagonal: bool
) -> np.ndarray:
    matrix = np.zeros((size, size))
    offset = 0 if include_diagonal else -1
    matrix[np.tril_indices(size, offset)] = values
    return matrix


class NormalFamily:
    """Multivariate normal with a full or diagonal covariance.

    Variables are the mean in units of the bound widths followed by the log
    standard deviations (diagonal) or the lower-triangular Cholesky factor
    with a log diagonal (full), both relative to the bound widths.
    """

    def __init__(
        self,
        lower: np.ndarray,
        upper: np.ndarray,
        dependence: Dependence,
        initial_relative_standard_deviation: float = 0.05,
    ):
        self._bounds = _Bounds(lower, upper)
        self._dependence = dependence
        self._initial_relative_standard_deviation = initial_relative_standard_deviation
        size = self._bounds.size
        full = dependence == Dependence.FULL
        self._number_of_scale_variables = (
            _number_of_lower_triangle_entries(size, True) if full else size
        )
        self.number_of_variables = size + self._number_of_scale_variables

    def initial_variables(self, center: np.ndarray) -> np.ndarray:
        size = self._bounds.size
        log_standard_deviation = np.log(self._initial_relative_standard_deviation)
        scale_variables = np.full(size, log_standard_deviation)
        if self._dependence == Dependence.FULL:
            scale_variables = _fill_lower_triangle(
                np.zeros(self._number_of_scale_variables), size, True
            )
            scale_variables[np.diag_indices(size)] = log_standard_deviation
            scale_variables = scale_variables[np.tril_indices(size)]
        return np.concatenate([self._bounds.to_unit(center), scale_variables])

    def sample(
        self, variables: np.ndarray, standard_normal_draws: np.ndarray
    ) -> np.ndarray:
        mean, cholesky_factor = self._mean_and_cholesky_factor(variables)
        return mean + standard_normal_draws @ cholesky_factor.T

    def entropy(self, variables: np.ndarray) -> float:
        _, cholesky_factor = self._mean_and_cholesky_factor(variables)
        size = self._bounds.size
        log_determinant = np.sum(np.log(np.diag(cholesky_factor)))
        return float(0.5 * size * np.log(2 * np.pi * np.e) + log_determinant)

    def describe(self, variables: np.ndarray) -> OrderedDict:
        mean, cholesky_factor = self._mean_and_cholesky_factor(variables)
        return OrderedDict(
            normal_mean=mean, normal_covariance=cholesky_factor @ cholesky_factor.T
        )

    def _mean_and_cholesky_factor(
        self, variables: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        size = self._bounds.size
        mean = self._bounds.lower + self._bounds.width * variables[:size]
        scale_variables = variables[size:]
        if self._dependence == Dependence.FULL:
            relative_factor = _fill_lower_triangle(scale_variables, size, True)
            diagonal = np.diag_indices(size)
            relative_factor[diagonal] = np.exp(relative_factor[diagonal])
        else:
            relative_factor = np.diag(np.exp(scale_variables))
        return mean, np.diag(self._bounds.width) @ relative_factor

    def __repr__(self) -> str:
        return f"NormalFamily({self._bounds!r}, {self._dependence})"


class _GaussianCopula:
    """Correlation of copula families, from unconstrained variables.

    The variables fill the strict lower triangle of a unit-diagonal matrix
    whose rows are normalized, giving a Cholesky factor of a correlation
    matrix that is positive definite for any variables.
    """

    def __init__(self, size: int, dependence: Dependence):
        self._size = size
        self.number_of_variables = (
            _number_of_lower_triangle_entries(size, False)
            if dependence == Dependence.FULL
            else 0
        )

    def cholesky_factor(self, variables: np.ndarray) -> np.ndarray:
        if self.number_of_variables == 0:
            return np.eye(self._size)
        factor = _fill_lower_triangle(variables, self._size, False)
        factor += np.eye(self._size)
        return factor / np.linalg.norm(factor, axis=1, keepdims=True)

    def correlated_probabilities(
        self, variables: np.ndarray, standard_normal_draws: np.ndarray
    ) -> np.ndarray:
        correlated = standard_normal_draws @ self.cholesky_factor(variables).T
        return np.clip(norm.cdf(correlated), _PROBABILITY_CLIP, 1.0 - _PROBABILITY_CLIP)

    def entropy_correction(self, variables: np.ndarray) -> float:
        """Return the copula's entropy contribution, 0.5 log det(R), which is
        minus the mutual information of the Gaussian copula."""
        return float(np.sum(np.log(np.diag(self.cholesky_factor(variables)))))

    def correlation(self, variables: np.ndarray) -> np.ndarray:
        factor = self.cholesky_factor(variables)
        return factor @ factor.T


class _UniformMarginals:
    """Uniform marginals on sub-intervals of the parameter bounds.

    The variables place the lower end of each interval as a logit fraction of
    the bounds, then the upper end as a logit fraction of what remains above it.
    """

    def __init__(self, bounds: _Bounds, initial_relative_half_width: float):
        self._bounds = bounds
        self._initial_relative_half_width = initial_relative_half_width
        self.number_of_variables = 2 * bounds.size

    def initial_variables(self, center: np.ndarray) -> np.ndarray:
        unit_center = self._bounds.to_unit(center)
        lower = np.clip(unit_center - self._initial_relative_half_width, 0, 1)
        upper = np.clip(unit_center + self._initial_relative_half_width, 0, 1)
        upper_fraction = (upper - lower) / (1.0 - lower)
        return logit(_clip_probability(np.concatenate([lower, upper_fraction])))

    def quantile(self, variables: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        lower, upper = self.interval(variables)
        return lower + (upper - lower) * probabilities

    def entropy(self, variables: np.ndarray) -> float:
        lower, upper = self.interval(variables)
        return float(np.sum(np.log(upper - lower)))

    def interval(self, variables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = self._bounds.size
        lower = self._bounds.lower + self._bounds.width * expit(variables[:size])
        upper = lower + (self._bounds.upper - lower) * expit(variables[size:])
        return lower, upper

    def describe(self, variables: np.ndarray) -> OrderedDict:
        lower, upper = self.interval(variables)
        return OrderedDict(uniform_lower_bounds=lower, uniform_upper_bounds=upper)


class _BetaMarginals:
    """Beta marginals scaled to the parameter bounds, with log shape variables."""

    def __init__(self, bounds: _Bounds, initial_relative_standard_deviation: float):
        self._bounds = bounds
        self._initial_relative_standard_deviation = initial_relative_standard_deviation
        self.number_of_variables = 2 * bounds.size

    def initial_variables(self, center: np.ndarray) -> np.ndarray:
        unit_mean = np.clip(self._bounds.to_unit(center), 0.01, 0.99)
        variance = self._initial_relative_standard_deviation**2
        concentration = np.maximum(unit_mean * (1 - unit_mean) / variance - 1, 2.0)
        alpha = unit_mean * concentration
        beta = (1 - unit_mean) * concentration
        return np.log(np.concatenate([alpha, beta]))

    def quantile(self, variables: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        alpha, beta = self.shapes(variables)
        unit_values = betaincinv(alpha, beta, probabilities)
        return self._bounds.lower + self._bounds.width * unit_values

    def entropy(self, variables: np.ndarray) -> float:
        alpha, beta = self.shapes(variables)
        unit_entropy = beta_distribution(alpha, beta).entropy()
        return float(np.sum(unit_entropy + np.log(self._bounds.width)))

    def shapes(self, variables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = self._bounds.size
        return np.exp(variables[:size]), np.exp(variables[size:])

    def describe(self, variables: np.ndarray) -> OrderedDict:
        alpha, beta = self.shapes(variables)
        return OrderedDict(
            beta_alpha=alpha,
            beta_beta=beta,
            beta_lower_bounds=self._bounds.lower,
            beta_upper_bounds=self._bounds.upper,
        )


def _clip_probability(values: np.ndarray) -> np.ndarray:
    return np.clip(values, _PROBABILITY_CLIP, 1.0 - _PROBABILITY_CLIP)


class CopulaFamily:
    """Uniform or beta marginals joined by an optional Gaussian copula.

    Variables are the marginal variables followed by the copula variables.
    Diagonal dependence gives independent marginals.
    """

    def __init__(
        self,
        marginals: _UniformMarginals | _BetaMarginals,
        size: int,
        dependence: Dependence,
    ):
        self._marginals = marginals
        self._copula = _GaussianCopula(size, dependence)
        self._dependence = dependence
        self.number_of_variables = (
            marginals.number_of_variables + self._copula.number_of_variables
        )

    def initial_variables(self, center: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                self._marginals.initial_variables(center),
                np.zeros(self._copula.number_of_variables),
            ]
        )

    def sample(
        self, variables: np.ndarray, standard_normal_draws: np.ndarray
    ) -> np.ndarray:
        marginal_variables, copula_variables = self._split(variables)
        probabilities = self._copula.correlated_probabilities(
            copula_variables, standard_normal_draws
        )
        return self._marginals.quantile(marginal_variables, probabilities)

    def entropy(self, variables: np.ndarray) -> float:
        marginal_variables, copula_variables = self._split(variables)
        return self._marginals.entropy(
            marginal_variables
        ) + self._copula.entropy_correction(copula_variables)

    def describe(self, variables: np.ndarray) -> OrderedDict:
        marginal_variables, copula_variables = self._split(variables)
        description = self._marginals.describe(marginal_variables)
        description["copula_correlation"] = self._copula.correlation(copula_variables)
        return description

    def _split(self, variables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        number_of_marginal_variables = self._marginals.number_of_variables
        return (
            variables[:number_of_marginal_variables],
            variables[number_of_marginal_variables:],
        )

    def __repr__(self) -> str:
        return f"CopulaFamily({type(self._marginals).__name__}, " f"{self._dependence})"


def make_uniform_family(
    lower: np.ndarray,
    upper: np.ndarray,
    dependence: Dependence,
    initial_relative_half_width: float = 0.1,
) -> CopulaFamily:
    """Return a uniform family on sub-intervals of the parameter bounds.

    :param lower: the parameter lower bounds.
    :param upper: the parameter upper bounds.
    :param dependence: independent marginals or a Gaussian copula.
    :param initial_relative_half_width: initial interval half width relative to
        the bound widths.
    """
    bounds = _Bounds(lower, upper)
    marginals = _UniformMarginals(bounds, initial_relative_half_width)
    return CopulaFamily(marginals, bounds.size, dependence)


def make_beta_family(
    lower: np.ndarray,
    upper: np.ndarray,
    dependence: Dependence,
    initial_relative_standard_deviation: float = 0.05,
) -> CopulaFamily:
    """Return a beta family scaled to the parameter bounds.

    :param lower: the parameter lower bounds.
    :param upper: the parameter upper bounds.
    :param dependence: independent marginals or a Gaussian copula.
    :param initial_relative_standard_deviation: initial standard deviation
        relative to the bound widths.
    """
    bounds = _Bounds(lower, upper)
    marginals = _BetaMarginals(bounds, initial_relative_standard_deviation)
    return CopulaFamily(marginals, bounds.size, dependence)
