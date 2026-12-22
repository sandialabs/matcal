"""
Variational inference for parameter uncertainty quantification.
"""

from collections import OrderedDict
from collections.abc import Callable
from enum import Enum

import numpy as np

from matcal.core.data import (
    Data,
    DataCollection,
    DataConditionerBase,
    MaxAbsDataConditioner,
)
from matcal.core.logger import initialize_matcal_logger
from matcal.core.models import ModelBase
from matcal.core.objective import Objective, ObjectiveCollection
from matcal.core.parameter_studies import (
    _CenteredFiniteDifferenceStudyBase,
    _create_samples_dict_from_samples_array,
    _estimate_noise_variance,
)
from matcal.core.parameters import Parameter, ParameterCollection
from matcal.core.repeat_residuals import (
    check_objectives_have_repeatable_residuals,
    extract_repeat_residual_matrices,
    residual_hessians_from_hessian,
    residual_sensitivities_from_gradient,
)
from matcal.core.state import State, StateCollection
from matcal.core.utilities import (
    check_item_is_correct_type,
    check_value_is_bool,
    check_value_is_nonnegative_real,
    check_value_is_positive_integer,
)
from matcal.core.variational_families import (
    Dependence,
    NormalFamily,
    VariationalFamily,
    make_beta_family,
    make_uniform_family,
)
from matcal.core.variational_forward_models import (
    DirectForwardModel,
    ForwardModelType,
    LinearForwardModel,
    QuadraticForwardModel,
    ResidualForwardModel,
)
from matcal.core.variational_objectives import (
    BayesianPosteriorObjective,
    EmbeddedErrorObjective,
    LogPrior,
    ObjectiveType,
    VariationalFit,
    VariationalObjective,
    fit_variational_family,
    flat_log_prior,
)

logger = initialize_matcal_logger(__name__)

_FAMILY_FACTORIES: dict[str, Callable[..., VariationalFamily]] = {
    "normal": NormalFamily,
    "uniform": make_uniform_family,
    "beta": make_beta_family,
}

_DEFAULT_OPTIMIZERS = {
    ForwardModelType.LINEAR: "L-BFGS-B",
    ForwardModelType.QUADRATIC: "L-BFGS-B",
    ForwardModelType.DIRECT: "Nelder-Mead",
}


def _parse_option[OptionType: Enum](
    value: str, enum_class: type[OptionType], name: str
) -> OptionType:
    check_item_is_correct_type(value, str, "VariationalInferenceStudy", name)
    valid_values = [member.value for member in enum_class]
    if value.lower() not in valid_values:
        raise ValueError(f"Unknown {name} '{value}'. Valid options are {valid_values}.")
    return enum_class(value.lower())


class VariationalInferenceStudy(_CenteredFiniteDifferenceStudyBase):
    """
    Use the MatCal
    :class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`
    to fit a surrogate distribution for the parameters about a calibrated
    parameter center, as an alternative to the
    :class:`~matcal.core.parameter_studies.LaplaceStudy`.

    The study needs repeat data. It evaluates a finite-difference stencil
    about the center, then maximizes an objective over a variational family
    using fixed random draws, so a seeded study is repeatable.

    Choose what the family approximates with
    :meth:`~matcal.core.variational_inference_study.VariationalInferenceStudy.set_objective`,
    how the model is evaluated with
    :meth:`~matcal.core.variational_inference_study.VariationalInferenceStudy.set_forward_model`
    and the family with
    :meth:`~matcal.core.variational_inference_study.VariationalInferenceStudy.set_variational_family`.
    Residuals of all objectives are compared in their raw data units under one
    noise level, so all fields of all objectives must share units.
    """

    study_class = "VariationalInferenceStudy"

    def __init__(self, *parameters: Parameter | ParameterCollection) -> None:
        super().__init__(*parameters)
        self._objective_type = ObjectiveType.EMBEDDED_ERROR
        self._forward_model_type = ForwardModelType.LINEAR
        self._family_name = "normal"
        self._dependence = Dependence.FULL
        self._number_of_samples = 200
        self._seed: int | None = None
        self._maximum_iterations = 1000
        self._log_prior: LogPrior = flat_log_prior
        self._noise_variance = 0.0
        self._estimate_noise = False
        self._family: VariationalFamily | None = None
        self._fit: VariationalFit | None = None

    def set_objective(self, objective: str = "embedded_error") -> None:
        """
        Select what the variational family approximates.

        ``"embedded_error"`` (default)
            Each repeat comes from its own parameter draw from the family, so
            the family describes repeat-to-repeat (model form) variability, as
            in the :class:`~matcal.core.parameter_studies.LaplaceStudy`. It does
            not shrink as repeats are added.

        ``"bayesian_posterior"``
            All repeats share one parameter value with Gaussian measurement
            noise, and the family approximates the Bayesian posterior by
            maximizing the evidence lower bound. It shrinks as data are added.
            The prior is flat unless one is set with
            :meth:`~matcal.core.variational_inference_study.VariationalInferenceStudy.set_log_prior`.

        :param objective: the objective name.
        :raises ValueError: if the objective is unknown.
        """
        self._objective_type = _parse_option(objective, ObjectiveType, "objective")

    def set_forward_model(self, forward_model: str = "linear") -> None:
        """
        Select how the study evaluates the model while fitting the family.

        ``"linear"`` (default)
            Linear expansion of the residuals from the central-difference
            gradient stencil. No evaluations beyond the stencil.

        ``"quadratic"``
            Quadratic expansion from the larger nested Hessian stencil.

        ``"direct"``
            Evaluates the model at every sample on every objective evaluation,
            using a derivative-free optimizer. Each objective evaluation runs
            one batch of ``number_of_samples`` model evaluations, so use it with
            fast models such as a :class:`~matcal.core.models.PythonModel` or a
            :class:`~matcal.core.models.MatCalSurrogateModel`. Samples outside
            the parameter bounds are evaluated at the nearest bound.

        :param forward_model: the forward model name.
        :raises ValueError: if the forward model is unknown.
        """
        self._forward_model_type = _parse_option(
            forward_model, ForwardModelType, "forward model"
        )
        if self._center is not None:
            self._setup_finite_difference()

    def set_variational_family(
        self, family: str = "normal", dependence: str = "full"
    ) -> None:
        """
        Select the variational family.

        ``"normal"``
            Multivariate normal. ``dependence="full"`` fits a full covariance
            and ``"diagonal"`` independent variances.

        ``"uniform"``
            Uniform on sub-intervals of the parameter bounds.

        ``"beta"``
            Beta distributions scaled to the parameter bounds.

        For uniform and beta, ``dependence="full"`` joins the marginals with a
        Gaussian copula with a fitted correlation matrix, and ``"diagonal"``
        makes them independent.

        :param family: the family name.
        :param dependence: ``"full"`` or ``"diagonal"``.
        :raises ValueError: if the family or dependence is unknown.
        """
        check_item_is_correct_type(family, str, "set_variational_family", "family")
        if family.lower() not in _FAMILY_FACTORIES:
            raise ValueError(
                f"Unknown variational family '{family}'. Valid "
                f"options are {list(_FAMILY_FACTORIES)}."
            )
        self._family_name = family.lower()
        self._dependence = _parse_option(dependence, Dependence, "dependence")

    def set_number_of_samples(self, number_of_samples: int = 200) -> None:
        """
        Set the number of fixed draws used to estimate the objective.

        :param number_of_samples: the number of draws, at least two.
        :raises ValueError: if fewer than two draws are requested.
        """
        check_value_is_positive_integer(number_of_samples, "number_of_samples")
        if number_of_samples < 2:
            raise ValueError(
                "The VariationalInferenceStudy needs at least two " "samples."
            )
        self._number_of_samples = number_of_samples

    def set_seed(self, seed: int) -> None:
        """
        Set the seed of the fixed draws.

        :param seed: the random number generator seed.
        """
        check_item_is_correct_type(seed, int, "set_seed", "seed")
        self._seed = seed

    def set_maximum_iterations(self, maximum_iterations: int = 1000) -> None:
        """
        Set the optimizer iteration limit.

        :param maximum_iterations: the iteration limit.
        """
        check_value_is_positive_integer(maximum_iterations, "maximum_iterations")
        self._maximum_iterations = maximum_iterations

    def set_log_prior(self, log_prior: LogPrior) -> None:
        """
        Set the log prior density for the ``"bayesian_posterior"`` objective.

        :param log_prior: callable that takes an array with one parameter
            sample per row, in study parameter order, and returns the log prior
            density of each row.
        :raises TypeError: if the log prior is not callable.
        """
        if not callable(log_prior):
            raise TypeError("The log prior must be callable.")
        self._log_prior = log_prior

    def set_noise_estimate(self, noise_estimate: float) -> None:
        """
        Set the standard deviation of the measurement noise for all data. The
        objectives need a positive noise level, set here or with
        :meth:`~matcal.core.variational_inference_study.VariationalInferenceStudy.set_estimate_noise`.

        :param noise_estimate: the noise standard deviation.
        """
        check_value_is_nonnegative_real(noise_estimate, "noise_estimate")
        self._noise_variance = noise_estimate**2
        self._estimate_noise = False

    def set_estimate_noise(self, estimate_noise: bool = True) -> None:
        """
        Estimate the noise standard deviation from the repeat residuals, as
        :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`
        does. The estimate is returned as
        ``estimated_noise_standard_deviation``.

        :param estimate_noise: whether to estimate the noise.
        """
        check_value_is_bool(estimate_noise, "estimate_noise")
        self._estimate_noise = estimate_noise

    def add_evaluation_set(
        self,
        model: ModelBase,
        objectives: Objective | ObjectiveCollection,
        data: Data | DataCollection | None = None,
        states: State | StateCollection | None = None,
        data_conditioner_class: type[DataConditionerBase] = MaxAbsDataConditioner,
    ) -> None:
        """
        Add an evaluation set as
        :meth:`~matcal.core.study_base.StudyBase.add_evaluation_set` does, and
        check that its objectives give residuals that can be compared repeat by
        repeat.

        :param model: the model that generates results for comparison to the
            data in the set.
        :param objectives: the objectives for the set.
        :param data: the repeat data for the set.
        :param states: a subset of the states in the data to evaluate.
        :param data_conditioner_class: the data conditioner class for the set.
        :raises StudyTypeError: if passed arguments are of the incorrect type.
        :raises ValueError: if an objective has vector residuals without an
            independent field.
        """
        super().add_evaluation_set(
            model, objectives, data, states, data_conditioner_class
        )
        check_objectives_have_repeatable_residuals(
            self._evaluation_sets, self.study_class
        )

    def sample_surrogate_posterior(
        self, number_of_samples: int, seed: int | None = None
    ) -> OrderedDict:
        """
        Draw samples from the fitted variational family.

        :param number_of_samples: the number of samples.
        :param seed: the random number generator seed.
        :return: the samples keyed by parameter name.
        :raises RuntimeError: if the study has not been launched.
        """
        if self._fit is None or self._family is None:
            raise RuntimeError(
                "The VariationalInferenceStudy must be launched "
                "before sampling the fitted family."
            )
        check_value_is_positive_integer(number_of_samples, "number_of_samples")
        draws = self._standard_normal_draws(number_of_samples, seed)
        samples = self._family.sample(self._fit.variables, draws)
        return _create_samples_dict_from_samples_array(samples.T, self._parameter_names)

    @property
    def _parameter_names(self) -> list[str]:
        return self._parameter_collection.get_item_names()

    def _get_finite_difference_evaluation_points(self):
        if self._forward_model_type == ForwardModelType.QUADRATIC:
            return self._finite_difference.compute_hessian_evaluation_points()
        return self._finite_difference.compute_gradient_evaluation_points()

    def _standard_normal_draws(
        self, number_of_samples: int, seed: int | None
    ) -> np.ndarray:
        generator = np.random.default_rng(seed)
        return generator.standard_normal(
            (number_of_samples, len(self._parameter_names))
        )

    def _bounds(self) -> tuple[np.ndarray, np.ndarray]:
        collection = self._parameter_collection
        lower = [collection[name].get_lower_bound() for name in self._parameter_names]
        upper = [collection[name].get_upper_bound() for name in self._parameter_names]
        return np.array(lower, dtype=float), np.array(upper, dtype=float)

    def _study_specific_postprocessing(self) -> None:
        residual_matrices = extract_repeat_residual_matrices(
            self._evaluation_sets, self._batch_results["objectives"]
        )
        center_residuals = residual_matrices[self._get_center_eval_index()].T
        self._finite_difference.set_function_values(residual_matrices)
        sensitivities = residual_sensitivities_from_gradient(self._gradient())
        output = self._noise_results(center_residuals, sensitivities)
        family = self._make_family()
        fit = self._fit_family(family, center_residuals, sensitivities)
        self._family, self._fit = family, fit
        output.update(self._fit_results(family, fit))
        self._results._set_outcome(output)
        self._log_fit_results(fit)

    def _noise_results(
        self, center_residuals: np.ndarray, sensitivities: np.ndarray
    ) -> OrderedDict:
        results = OrderedDict()
        if self._estimate_noise:
            self._noise_variance = _estimate_noise_variance(
                center_residuals, sensitivities
            )
            results["estimated_noise_standard_deviation"] = np.sqrt(
                self._noise_variance
            )
        return results

    def _make_family(self) -> VariationalFamily:
        lower, upper = self._bounds()
        return _FAMILY_FACTORIES[self._family_name](lower, upper, self._dependence)

    def _fit_family(
        self,
        family: VariationalFamily,
        center_residuals: np.ndarray,
        sensitivities: np.ndarray,
    ) -> VariationalFit:
        objective = self._make_objective(center_residuals)
        forward_model = self._make_forward_model(center_residuals, sensitivities)
        draws = self._standard_normal_draws(self._number_of_samples, self._seed)
        logger.info(f"Fitting the {self._family_name} variational family...")
        return fit_variational_family(
            family,
            objective,
            forward_model,
            family.initial_variables(self.mean),
            draws,
            _DEFAULT_OPTIMIZERS[self._forward_model_type],
            self._maximum_iterations,
        )

    def _make_objective(self, center_residuals: np.ndarray) -> VariationalObjective:
        if self._objective_type == ObjectiveType.BAYESIAN_POSTERIOR:
            return BayesianPosteriorObjective(
                center_residuals, self._noise_variance, self._log_prior
            )
        return EmbeddedErrorObjective(center_residuals, self._noise_variance)

    def _make_forward_model(
        self, center_residuals: np.ndarray, sensitivities: np.ndarray
    ) -> ResidualForwardModel:
        if self._forward_model_type == ForwardModelType.QUADRATIC:
            hessians = residual_hessians_from_hessian(self._finite_difference.hessian())
            return QuadraticForwardModel(self.mean, sensitivities, hessians)
        if self._forward_model_type == ForwardModelType.DIRECT:
            lower, upper = self._bounds()
            return DirectForwardModel(
                center_residuals[0], self._evaluate_first_repeat_residuals, lower, upper
            )
        return LinearForwardModel(self.mean, sensitivities)

    def _evaluate_first_repeat_residuals(
        self, parameter_samples: np.ndarray
    ) -> np.ndarray:
        parameter_sets = [
            OrderedDict(zip(self._parameter_names, map(float, row)))
            for row in parameter_samples
        ]
        batch_results = self._matcal_evaluate_parameter_sets_batch(parameter_sets)
        residual_matrices = extract_repeat_residual_matrices(
            self._evaluation_sets, batch_results["objectives"]
        )
        return np.array([matrix[:, 0] for matrix in residual_matrices])

    def _fit_results(
        self, family: VariationalFamily, fit: VariationalFit
    ) -> OrderedDict:
        draws = self._standard_normal_draws(self._number_of_samples, self._seed)
        samples = family.sample(fit.variables, draws)
        results = OrderedDict(
            parameter_order=self._parameter_names,
            parameter_center=self.mean,
            variational_family=self._family_name,
            dependence=self._dependence.value,
            objective=self._objective_type.value,
            forward_model=self._forward_model_type.value,
            mean=np.mean(samples, axis=0),
            covariance=np.atleast_2d(np.cov(samples.T)),
            objective_value=fit.objective_value,
            optimizer_success=fit.success,
            optimizer_message=fit.message,
        )
        results.update(family.describe(fit.variables))
        return results

    def _log_fit_results(self, fit: VariationalFit) -> None:
        outcome = self._results.outcome
        logger.info(f"Variational family mean:\n{outcome['mean']!r}\n")
        logger.info(f"Variational family covariance:\n{outcome['covariance']!r}\n")
        if not fit.success:
            logger.warning(f"The variational fit did not converge: {fit.message}")
