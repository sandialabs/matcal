"""
Forward models for the
:class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`.

A forward model returns the change of the model residuals between parameter
samples and the parameter center, ``m(theta) - m(theta_center)``, with one row
per sample and one column per residual. The residual change does not depend on
the repeat, because only the data differ between repeats.
"""

from collections.abc import Callable
from enum import Enum
from typing import Protocol

import numpy as np

from matcal.core.logger import initialize_matcal_logger

logger = initialize_matcal_logger(__name__)


class ForwardModelType(Enum):
    """How the study evaluates the model while fitting the family."""

    LINEAR = "linear"
    QUADRATIC = "quadratic"
    DIRECT = "direct"


class ResidualForwardModel(Protocol):
    """Interface of a forward model used by the variational objectives."""

    def residual_changes(self, parameter_samples: np.ndarray) -> np.ndarray:
        """Return residual changes from the center, one row per sample."""


class LinearForwardModel:
    """First-order expansion of the residuals about the center.

    :param center: the parameter center.
    :param sensitivities: residual sensitivities, n_residuals x n_parameters.
    """

    def __init__(self, center: np.ndarray, sensitivities: np.ndarray):
        self._center = np.asarray(center, dtype=float)
        self._sensitivities = np.asarray(sensitivities, dtype=float)

    def residual_changes(self, parameter_samples: np.ndarray) -> np.ndarray:
        return (parameter_samples - self._center) @ self._sensitivities.T

    def __repr__(self) -> str:
        return f"LinearForwardModel(shape={self._sensitivities.shape})"


class QuadraticForwardModel:
    """Second-order expansion of the residuals about the center.

    :param center: the parameter center.
    :param sensitivities: residual sensitivities, n_residuals x n_parameters.
    :param hessians: residual Hessians, n_residuals x n_parameters x n_parameters.
    """

    def __init__(
        self, center: np.ndarray, sensitivities: np.ndarray, hessians: np.ndarray
    ):
        self._linear_model = LinearForwardModel(center, sensitivities)
        self._center = np.asarray(center, dtype=float)
        self._hessians = np.asarray(hessians, dtype=float)

    def residual_changes(self, parameter_samples: np.ndarray) -> np.ndarray:
        steps = parameter_samples - self._center
        second_order = 0.5 * np.einsum("ni,kij,nj->nk", steps, self._hessians, steps)
        return self._linear_model.residual_changes(parameter_samples) + second_order

    def __repr__(self) -> str:
        return f"QuadraticForwardModel(shape={self._hessians.shape})"


class DirectForwardModel:
    """Residual changes from model evaluations at the samples.

    Samples outside the parameter bounds are moved to the nearest bound before
    they are evaluated, because MatCal models only accept parameters within
    their bounds.

    :param center_residuals: model residuals at the center for one repeat.
    :param evaluate_residuals: callable that evaluates the model at a batch of
        parameter samples and returns the residuals for the same repeat, one
        row per sample.
    :param lower: the parameter lower bounds.
    :param upper: the parameter upper bounds.
    """

    def __init__(
        self,
        center_residuals: np.ndarray,
        evaluate_residuals: Callable[[np.ndarray], np.ndarray],
        lower: np.ndarray,
        upper: np.ndarray,
    ):
        self._center_residuals = np.asarray(center_residuals, dtype=float)
        self._evaluate_residuals = evaluate_residuals
        self._lower = np.asarray(lower, dtype=float)
        self._upper = np.asarray(upper, dtype=float)

    def residual_changes(self, parameter_samples: np.ndarray) -> np.ndarray:
        bounded_samples = np.clip(parameter_samples, self._lower, self._upper)
        if not np.array_equal(bounded_samples, parameter_samples):
            logger.warning(
                "Variational samples outside the parameter bounds were "
                "moved to the bounds for model evaluation."
            )
        residuals = np.atleast_2d(self._evaluate_residuals(bounded_samples))
        return residuals - self._center_residuals

    def __repr__(self) -> str:
        return f"DirectForwardModel(number_of_residuals={len(self._center_residuals)})"
