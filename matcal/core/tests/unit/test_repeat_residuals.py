import numpy as np

from matcal.core.data import (
    DataCollection,
    ReturnPassedDataConditioner,
    convert_dictionary_to_data,
)
from matcal.core.models import PythonModel
from matcal.core.objective import DirectCurveBasedInterpolatedObjective, Objective
from matcal.core.parameter_studies import LaplaceStudy
from matcal.core.parameters import Parameter
from matcal.core.repeat_residuals import (
    _combine_array_list_into_zero_padded_single_array,
    _get_single_response_set,
    check_objectives_have_repeatable_residuals,
    extract_repeat_residual_matrices,
    maximum_number_of_repeats,
    residual_hessians_from_hessian,
    residual_sensitivities_from_gradient,
)
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest


def scalar_model(a):
    return {"x": 1.0, "y": a}


def curve_model(a):
    x = np.linspace(0, 1, 4)
    return {"x": x, "y": a * x}


def _make_study(model_function, data_dicts, objective):
    study = LaplaceStudy(Parameter("a", 0, 10))
    data = DataCollection(
        "test", *[convert_dictionary_to_data(values) for values in data_dicts]
    )
    study.add_evaluation_set(
        PythonModel(model_function),
        objective,
        data,
        data_conditioner_class=ReturnPassedDataConditioner,
    )
    return study


class TestRepeatResidualChecks(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)

    def test_scalar_and_independent_field_objectives_pass(self):
        scalar_study = _make_study(scalar_model, [{"x": 1, "y": 1}], Objective("y"))
        check_objectives_have_repeatable_residuals(
            scalar_study._evaluation_sets, "Test"
        )
        curve_study = _make_study(
            curve_model,
            [curve_model(1)],
            DirectCurveBasedInterpolatedObjective("x", "y"),
        )
        check_objectives_have_repeatable_residuals(curve_study._evaluation_sets, "Test")

    def test_vector_objective_without_independent_field_raises(self):
        with self.assertRaisesRegex(ValueError, "LaplaceStudy only accepts"):
            _make_study(curve_model, [curve_model(1)], Objective("y"))

    def test_maximum_number_of_repeats(self):
        study = _make_study(
            scalar_model, [{"x": 1, "y": value} for value in (1, 2, 3)], Objective("y")
        )
        self.assertEqual(maximum_number_of_repeats(study._evaluation_sets), 3)
        self.assertEqual(maximum_number_of_repeats({}), 0)


class TestExtractRepeatResidualMatrices(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)

    def _launch(self, model_function, data_dicts, objective):
        study = _make_study(model_function, data_dicts, objective)
        study.set_parameter_center(a=2)
        study.set_calibrate_covariance(False)
        study.set_initial_covariance_estimator("svd_pinv")
        study.set_noise_estimate(0.1)
        study.launch()
        return study

    def test_scalar_residuals_have_one_column_per_repeat(self):
        study = self._launch(
            scalar_model, [{"x": 1, "y": 1}, {"x": 1, "y": 1.5}], Objective("y")
        )
        matrices = extract_repeat_residual_matrices(
            study._evaluation_sets, study._batch_results["objectives"]
        )
        self.assertEqual(len(matrices), 3)
        self.assert_close_arrays(matrices[0], [[1.0, 0.5]])

    def test_curve_residuals_have_one_row_per_point(self):
        study = self._launch(
            curve_model,
            [curve_model(1), curve_model(1.5)],
            DirectCurveBasedInterpolatedObjective("x", "y"),
        )
        matrices = extract_repeat_residual_matrices(
            study._evaluation_sets, study._batch_results["objectives"]
        )
        x = np.linspace(0, 1, 4)
        self.assert_close_arrays(matrices[0], np.array([x, 0.5 * x]).T)

    def test_single_response_with_length_raises(self):
        study = self._launch(
            scalar_model, [{"x": 1, "y": 1}, {"x": 1, "y": 1.5}], Objective("y")
        )
        residuals = study._batch_results["objectives"][0]
        model_objectives = next(iter(residuals.values()))
        residuals_dc = next(iter(model_objectives.values())).residuals
        state = next(iter(residuals_dc.keys()))
        residuals_dc[state][0] = convert_dictionary_to_data({"y": [1.0, 2.0]})
        with self.assertRaises(RuntimeError):
            _get_single_response_set(residuals_dc)


class TestResidualArrayHelpers(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)

    def test_combine_zero_pads_columns(self):
        arrays = (np.ones((2, 1)), 2 * np.ones((1, 3)))
        combined = _combine_array_list_into_zero_padded_single_array(arrays)
        self.assert_close_arrays(combined, [[1, 0, 0], [1, 0, 0], [2, 2, 2]])

    def test_sensitivities_use_first_repeat(self):
        gradient = np.zeros((2, 3, 4))
        gradient[0, :, 0] = [1, 2, 3]
        gradient[1, :, 0] = [4, 5, 6]
        gradient[:, :, 1:] = 100
        sensitivities = residual_sensitivities_from_gradient(gradient)
        self.assert_close_arrays(sensitivities, [[1, 4], [2, 5], [3, 6]])

    def test_hessians_shapes(self):
        hessian = np.arange(2 * 2 * 3 * 2, dtype=float).reshape(2, 2, 3, 2)
        self.assertEqual(residual_hessians_from_hessian(hessian).shape, (3, 2, 2))
        self.assert_close_arrays(
            residual_hessians_from_hessian(hessian)[1], hessian[:, :, 1, 0]
        )
        self.assertEqual(
            residual_hessians_from_hessian(hessian[..., 0]).shape, (3, 2, 2)
        )
        self.assertEqual(residual_hessians_from_hessian(np.eye(2)).shape, (1, 2, 2))

    def test_hessians_bad_shape_raises(self):
        with self.assertRaises(RuntimeError):
            residual_hessians_from_hessian(np.ones(3))
