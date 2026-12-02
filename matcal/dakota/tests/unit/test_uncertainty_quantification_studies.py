from types import SimpleNamespace

import numpy as np

from matcal.core.data import (
    MaxAbsDataConditioner,
    ReturnPassedDataConditioner,
    convert_dictionary_to_data,
)
from matcal.core.models import PythonModel
from matcal.core.objective import CurveBasedInterpolatedObjective
from matcal.core.parameters import Parameter, ParameterCollection
from matcal.core.residuals import NoiseWeightingConstant
from matcal.core.restart_file import BatchRestartNone
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest

from matcal.dakota.tests.unit.test_dakota_studies_base import TestDakotaStudyBase
from matcal.dakota.tests.unit.test_input_file_writer import (TestDakotaFileBase, 
                                                             get_param_collection)
from matcal.dakota.dakota_constants import DAKOTA_MCMC_CHAIN_FILE
from matcal.dakota.uncertainty_quantification_studies import _DakotaQuesoFileAM, DramBayesianCalibrationStudy
from matcal.dakota.uncertainty_quantification_studies import (
    _DakotaMuqFileDram,
    _DakotaQuesoFileDram,
    _get_likelihood_residuals,
    logger as uq_logger,
)
from matcal.dakota.uncertainty_quantification_studies import AdaptiveMetropolisBayesianCalibrationStudy


def _assert_bayes_conditioner_defaults(test):
    """Bayesian studies default to no conditioning but accept others."""
    study = test._study_class(test.parameter_collection)
    study.add_evaluation_set(test.mock_model, test.objective, test.gold_results)
    objective_set = study._evaluation_sets[test.mock_model]._objective_sets[-1]
    test.assertEqual(objective_set._conditioner_class, ReturnPassedDataConditioner)
    study = test._study_class(test.parameter_collection)
    study.add_evaluation_set(test.mock_model, test.objective, test.gold_results,
                             data_conditioner_class=MaxAbsDataConditioner)
    objective_set = study._evaluation_sets[test.mock_model]._objective_sets[-1]
    test.assertEqual(objective_set._conditioner_class, MaxAbsDataConditioner)


class TestDakotaQuesoFile(TestDakotaFileBase.CommonTests):
    _dakota_file_class = _DakotaQuesoFileAM

    def setUp(self, file=__file__) -> None:
        super().setUp(file)
        self.df = self._dakota_file_class()
        self.pc = get_param_collection(Parameter.distributions.uniform_uncertain)
        self.df.set_proposal_covariance(0.1)

    def test_set_number_of_samples(self):
        with self.assertRaises(TypeError):
            self.df.set_number_of_samples("foo")
        with self.assertRaises(ValueError):
            self.df.set_number_of_samples(-1)
        self.assertEqual(self.df.get_number_of_samples(), 100)
        self.df.set_number_of_samples(10)
        self.assertEqual(self.df.get_number_of_samples(), 10)

    def test_set_number_of_burnin_samples(self):
        with self.assertRaises(TypeError):
            self.df.set_number_of_burnin_samples("foo")
        with self.assertRaises(ValueError):
            self.df.set_number_of_burnin_samples(-1)
        self.assertEqual(self.df.get_number_of_burnin_samples(), 10)
        self.df.set_number_of_burnin_samples(100)
        self.assertEqual(self.df.get_number_of_burnin_samples(), 100)

    def test_set_seed(self):
        self.assertEqual(None, self.df.get_seed())
        self.df.set_seed(100)
        self.assertEqual(100, self.df.get_seed())

        with self.assertRaises(TypeError):
            self.df.set_seed(0.1)
        with self.assertRaises(ValueError):
            self.df.set_seed(-1)

        self.df.set_random_seed(200)
        self.assertEqual(200, self.df.get_seed())    

    def test_set_proposal_covariance(self):
        df = self._dakota_file_class()

        with self.assertRaises(ValueError):
            df.set_proposal_covariance(-0.01)
        with self.assertRaises(ValueError):
            df.set_proposal_covariance(1.0, -0.01)

        self.assertIsNone(df.get_proposal_covariance())
        df.set_proposal_covariance("diagonal values 1.0 2.0")
        self.assertEqual(df.get_proposal_covariance(), "diagonal values 1.0 2.0")
        df.set_proposal_covariance(1.0, 0.01)
        self.assertEqual(df.get_proposal_covariance(), "diagonal values 1.0 0.01")
        df.set_proposal_covariance(1.0)
        self.assertEqual(df.get_proposal_covariance(), "diagonal values 1.0")

    def test_input_exports_chain_points_file(self):
        self.df.populate_variables(self.pc)
        self.df.set_number_of_expected_responses(10)
        input_string = self.df.get_input_string()
        expected = f'export_chain_points_file = "{DAKOTA_MCMC_CHAIN_FILE}"'
        self.assertIn(expected, input_string)


class TestDakotaQuesoDramFile(TestDakotaQuesoFile):
    _dakota_file_class = _DakotaQuesoFileDram


class TestDakotaMuqDramFile(TestDakotaQuesoFile):
    _dakota_file_class = _DakotaMuqFileDram

    def test_input_selects_muq_dram(self):
        self.df.populate_variables(self.pc)
        self.df.set_number_of_expected_responses(10)
        input_string = self.df.get_input_string()
        self.assertIn("muq", input_string)
        self.assertIn("dram", input_string)


class TestAMBayesStudy(TestDakotaStudyBase.CommonTests):
    _study_class = AdaptiveMetropolisBayesianCalibrationStudy

    def setUp(self):
        super().setUp(__file__)

    def test_add_eval_sets_with_conditioner(self):
        _assert_bayes_conditioner_defaults(self)

    def _set_study_specific_options(self, study):
        study.set_proposal_covariance(1.)
        study.set_number_of_samples(10)
        study.set_number_of_burnin_samples(5)
        study.set_random_seed(123)
        study.run_in_serial()
        self.param = Parameter("a", 0, 10, distribution="uniform_uncertain")
        self.parameter_collection = ParameterCollection("Test", self.param)

    def calibration_test_asserts(self, results):
        gold_result = {'parameters': {'a': 5.0},
                        'covariance': np.nan,
                        'mean': {'a': 4.136889e+00},
                        'stddev': {'a': 9.933130e-01},
                        'correlation': [-0.2609632490660545]}
        self.assertAlmostEqual(results["parameters"]["a"], gold_result["parameters"]["a"])
        self.assertAlmostEqual(results["mean"]["a"], gold_result["mean"]["a"], delta=1e-5)
        self.assertAlmostEqual(results["stddev"]["a"], gold_result["stddev"]["a"], delta=1e-5)
        self.assertAlmostEqual(results["correlation"][0], gold_result["correlation"][0], delta=1e-5)

# Because this is a function that wraps the DramClasses it behaves badly if self
# is passed. this wrapper removes the self. 
def TestWrapperForDramBayesianCalibrationStudy(self, *args, **kwdargs):
    return DramBayesianCalibrationStudy(*args, **kwdargs)


class TestDramBayesStudy(TestDakotaStudyBase.CommonTests):
    _study_class = TestWrapperForDramBayesianCalibrationStudy

    def setUp(self):
        super().setUp(__file__)

    def test_add_eval_sets_with_conditioner(self):
        _assert_bayes_conditioner_defaults(self)

    def _set_study_specific_options(self, study):
        study.set_proposal_covariance(1.)
        study.set_number_of_samples(10)
        study.set_number_of_burnin_samples(5)
        study.set_random_seed(123)
        study.run_in_serial()
        self.param = Parameter("a", 0, 10, distribution="uniform_uncertain")
        self.parameter_collection = ParameterCollection("Test", self.param)

    def calibration_test_asserts(self, results):
        gold_result = {'parameters': {'a': 5.0},
                        'covariance': np.nan,
                        'mean': {'a': 4.136889e+00},
                        'stddev': {'a': 9.933130e-01},
                        'correlation': [-0.2609632490660545]}
        self.assertAlmostEqual(results["parameters"]["a"], gold_result["parameters"]["a"])
        self.assertAlmostEqual(results["mean"]["a"], gold_result["mean"]["a"], delta=1e-5)
        self.assertAlmostEqual(results["stddev"]["a"], gold_result["stddev"]["a"], delta=1e-5)
        self.assertAlmostEqual(results["correlation"][0], gold_result["correlation"][0], delta=1e-5)

LIKELIHOOD_X = np.linspace(0.0, 1.0, 8)
LIKELIHOOD_NOISE = 0.05


def likelihood_linear_model(a: float) -> dict:
    return {"x": LIKELIHOOD_X, "y": a * LIKELIHOOD_X + 10.0}


class TestBayesLikelihoodResiduals(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)
        rng = np.random.default_rng(3)
        values = likelihood_linear_model(2.0)
        values["y"] = values["y"] + rng.normal(0.0, LIKELIHOOD_NOISE, len(LIKELIHOOD_X))
        self.data = convert_dictionary_to_data(values)

    def _make_study(self, objective, **evaluation_set_options):
        parameter = Parameter("a", 0, 5, 2.1, distribution="uniform_uncertain")
        study = DramBayesianCalibrationStudy(parameter)
        study.add_evaluation_set(PythonModel(likelihood_linear_model), objective,
                                 self.data, **evaluation_set_options)
        study.set_proposal_covariance(0.1)
        return study

    def _make_noise_weighted_objective(self):
        objective = CurveBasedInterpolatedObjective("x", "y")
        objective.set_field_weights(NoiseWeightingConstant(y=LIKELIHOOD_NOISE))
        return objective

    def test_residuals_sent_to_dakota_are_noise_normalized(self):
        study = self._make_study(self._make_noise_weighted_objective())
        study._parameter_batch_evaluator = study._initialize_study_and_batch_evaluator()
        study._restart_obj = BatchRestartNone(None, None)
        dakota_input = {"functions": len(LIKELIHOOD_X), "variables": 1, "cv": [2.1],
                        "cv_labels": ["a"]}
        results = study._matcal_evaluate_parameter_sets_batch(dakota_input)
        if isinstance(results, list):
            results = results[0]
        expected = (likelihood_linear_model(2.1)["y"] - self.data["y"]) / LIKELIHOOD_NOISE
        self.assert_close_arrays(np.ravel(results["fns"]), expected)

    def test_noise_weighted_unconditioned_study_does_not_warn(self):
        with self.assertNoLogs(uq_logger, level="WARNING"):
            self._make_study(self._make_noise_weighted_objective())

    def test_warns_for_objective_without_noise_weighting(self):
        with self.assertLogs(uq_logger, level="WARNING") as logs:
            self._make_study(CurveBasedInterpolatedObjective("x", "y"))
        self.assertTrue(any("no noise weighting" in line for line in logs.output))

    def test_warns_for_data_conditioning(self):
        with self.assertLogs(uq_logger, level="WARNING") as logs:
            self._make_study(self._make_noise_weighted_objective(),
                             data_conditioner_class=MaxAbsDataConditioner)
        self.assertTrue(any("MaxAbsDataConditioner" in line for line in logs.output))

    def test_explicit_return_passed_conditioner_does_not_warn(self):
        with self.assertNoLogs(uq_logger, level="WARNING"):
            self._make_study(self._make_noise_weighted_objective(),
                             data_conditioner_class=ReturnPassedDataConditioner)


class TestGetLikelihoodResiduals(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)

    @staticmethod
    def _result(values):
        return SimpleNamespace(
            get_flattened_weighted_conditioned_residuals=lambda: np.array(values))

    def test_concatenates_models_and_objectives_per_evaluation(self):
        batch = {
            "matcal_workdir.1": {"model_a": {"obj_1": self._result([1.0, 2.0]),
                                             "obj_2": self._result([3.0])},
                                 "model_b": {"obj_1": self._result([4.0])}},
            "matcal_workdir.2": {"model_a": {"obj_1": self._result([5.0])}},
        }
        residuals = _get_likelihood_residuals(batch)
        self.assert_close_arrays(residuals[0], [1.0, 2.0, 3.0, 4.0])
        self.assert_close_arrays(residuals[1], [5.0])
