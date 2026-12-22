"""
Residuals of repeat data at study evaluation points.

The embedded-error studies (:class:`~matcal.core.parameter_studies.LaplaceStudy`
and :class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`)
compare a model with every repeat of the experimental data. These functions
collect the residuals of all objectives into one matrix per evaluation, with one
row per residual and one column per repeat, and turn finite-difference results of
those matrices into residual sensitivities and Hessians.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from matcal.core.data import DataCollectionStatistics


def check_objectives_have_repeatable_residuals(
    evaluation_sets: Mapping, study_class: str
) -> None:
    """Raise if repeat residuals of an objective cannot be compared.

    Repeats can only be compared when each residual has length one or when the
    objective has an independent field to interpolate the repeats to.

    :param evaluation_sets: the study evaluation sets keyed by model.
    :param study_class: the study name used in the error message.
    :raises ValueError: if an objective has more than one QoI per repeat and
        no independent field.
    """
    for eval_set in evaluation_sets.values():
        for obj_set in eval_set.objective_sets:
            for obj_name, objective in obj_set.objectives.items():
                if (
                    _objective_has_more_than_one_qoi(obj_set, obj_name)
                    and not objective.has_independent_field()
                ):
                    raise ValueError(
                        f"The {study_class} only accepts residuals/objectives of "
                        "length 1 or objectives with independent fields variables"
                        " so that repeat data can be compared at common"
                        " independent variable locations."
                    )


def _objective_has_more_than_one_qoi(obj_set: Any, obj_name: str) -> bool:
    conditioned_exp_qois = obj_set.conditioned_experiment_qoi_collection[obj_name]
    return any(
        data.length > 1
        for state in conditioned_exp_qois
        for data in conditioned_exp_qois[state]
    )


def maximum_number_of_repeats(evaluation_sets: Mapping) -> int:
    """Return the largest number of repeat data sets for any state of any
    objective; this is the number of repeats in the residual matrix.

    :param evaluation_sets: the study evaluation sets keyed by model.
    """
    repeat_counts = [
        len(qois[state])
        for eval_set in evaluation_sets.values()
        for obj_set in eval_set.objective_sets
        for qois in obj_set.conditioned_experiment_qoi_collection.values()
        for state in qois
    ]
    return max(repeat_counts, default=0)


def extract_repeat_residual_matrices(
    evaluation_sets: Mapping, batch_objectives: Sequence
) -> list[np.ndarray]:
    """Return one residual matrix per evaluation of a batch.

    Each matrix has one row per residual and one column per repeat. Residuals of
    objectives with an independent field are interpolated to common independent
    field values. Objectives with fewer repeats are zero padded.

    :param evaluation_sets: the study evaluation sets keyed by model.
    :param batch_objectives: the objective results of each evaluation of a
        batch, keyed by model name then objective name.
    """
    residual_matrices = []
    for evaluation_objectives in batch_objectives:
        sub_matrices = []
        for model, eval_set in evaluation_sets.items():
            for obj_set in eval_set.objective_sets:
                for obj_name, objective in obj_set.objectives.items():
                    residuals = evaluation_objectives[model.name][obj_name].residuals
                    sub_matrices += _get_objective_residual_arrays(
                        residuals, objective, obj_set.data_collection
                    )
        combined = _combine_array_list_into_zero_padded_single_array(sub_matrices)
        residual_matrices.append(np.atleast_2d(combined))
    return residual_matrices


def _get_objective_residual_arrays(
    residuals_dc: Any, objective: Any, exp_dc: Any
) -> list[np.ndarray]:
    if objective.has_independent_field():
        return _get_interpolated_responses(
            residuals_dc, exp_dc, objective.independent_field
        )
    return _get_single_response_set(residuals_dc)


def _get_interpolated_responses(
    residuals_dc: Any, exp_dc: Any, indep_field: str
) -> list[np.ndarray]:
    data_stats = DataCollectionStatistics()
    combined_interpolated_residuals = []
    for state in residuals_dc:
        interpolated_resids = (
            data_stats._interpolate_state_data_to_common_independent_variable(
                indep_field, residuals_dc, state, exp_dc
            )
        )
        interpolated_resids.pop(indep_field)
        for field in interpolated_resids:
            combined_interpolated_residuals.append(
                np.atleast_2d(interpolated_resids[field]).T
            )
    return combined_interpolated_residuals


def _get_single_response_set(response_dc: Any) -> list[np.ndarray]:
    combined_responses = []
    for state in response_dc:
        for field in response_dc.state_common_field_names(state):
            combined_resids_current_field = []
            for data in response_dc[state]:
                if data.length > 1:
                    raise RuntimeError(
                        "Error extracting repeat residuals:"
                        " a residual has more than one value."
                        " Contact MatCal support"
                    )
                combined_resids_current_field.append(data[field][0])
            combined_responses.append(np.atleast_2d(combined_resids_current_field))
    return combined_responses


def _combine_array_list_into_zero_padded_single_array(
    arrays: Sequence[np.ndarray],
) -> np.ndarray:
    """Stack arrays by rows, zero padding the columns (repeats) to the widest
    array."""
    max_columns = max((array.shape[1] for array in arrays), default=0)
    number_of_rows = sum(array.shape[0] for array in arrays)
    combined_array = np.zeros((number_of_rows, max_columns))
    start_row = 0
    for array in arrays:
        end_row = start_row + array.shape[0]
        combined_array[start_row:end_row, 0 : array.shape[1]] = deepcopy(array)
        start_row = end_row
    return combined_array


def residual_sensitivities_from_gradient(gradient: np.ndarray) -> np.ndarray:
    """Return the residual sensitivity matrix from a finite-difference gradient.

    The gradient of the residual matrices has one entry per parameter, residual
    and repeat. The model sensitivity does not depend on the repeat, so the first
    (most populated) repeat is used.

    :param gradient: the finite-difference gradient of the residual matrices.
    :return: the sensitivities, with shape n_residuals x n_parameters.
    """
    return np.atleast_3d(gradient).T[0, :, :]


def residual_hessians_from_hessian(hessian: np.ndarray) -> np.ndarray:
    """Return residual Hessians from a finite-difference Hessian.

    The finite-difference Hessian of the residual matrices has shape
    n_parameters x n_parameters x n_residuals x n_repeats (or lower rank for
    scalar residuals or a single repeat). As for the sensitivities, the first
    repeat is used.

    :param hessian: the finite-difference Hessian of the residual matrices.
    :return: the Hessians, with shape n_residuals x n_parameters x n_parameters.
    :raises RuntimeError: if the Hessian shape is not recognized.
    """
    residual_hessians = np.asarray(hessian)
    if residual_hessians.ndim == 4:
        residual_hessians = residual_hessians[:, :, :, 0]
    elif residual_hessians.ndim == 2:
        residual_hessians = residual_hessians[:, :, np.newaxis]
    elif residual_hessians.ndim != 3:
        raise RuntimeError(
            "Unexpected residual Hessian shape: " f"{residual_hessians.shape}"
        )
    return np.moveaxis(residual_hessians, -1, 0)
