"""Production tests for matcal/dakota/local_calibration_studies.py."""
import os
from matcal.core.logger import matcal_print_message
import numpy as np
import shutil
from matcal.core import *
from matcal.core.data import convert_dictionary_to_data
from matcal.dakota.local_calibration_studies import GradientCalibrationStudy
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest
from matcal import *


def my_function(**param_dict):
    import numpy as np
    x = np.linspace(0, 10, 25)
    y = param_dict['m'] * x
    if "restart_kill" in param_dict:
        if param_dict['m'] < 1e6:
            return None
    return {"x": x, "y": y}

def get_goal_data():
    return convert_dictionary_to_data(my_function(m=2))

class OneParameterPythonTest(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)
        self.error_tol = 1e-6

    def test_calibration(self):
        err_tol = .002

        slope = Parameter("m", 0., 100.)
        parameter_collection = ParameterCollection("one_parameter", slope)

        curve_data = get_goal_data()

        model = PythonModel(my_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        objective = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)

        results = calibration.launch()
        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)

    def test_calibration_max_extractor_obj_multiple_data_sets(self):

        slope = Parameter("m", 0., 100.)
        parameter_collection = ParameterCollection("one_parameter", slope)

        curve_data = get_goal_data()
        curve_data_2 = curve_data.copy()

        model = PythonModel(my_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        objective = Objective("x", "y")
        objective.set_qoi_extractors(MaxExtractor("y"))
        dc = DataCollection("test", curve_data, curve_data_2)
        calibration.add_evaluation_set(model, objective, dc)
        calibration.set_core_limit(6)

        results = calibration.launch()
        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)

    def test_calibration_small_steps(self):
        step_size = 1e-3

        slope = Parameter("m", 0., 100.)
        parameter_collection = ParameterCollection("one_parameter", slope)

        curve_data = get_goal_data()

        model = PythonModel(my_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        objective = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)
        calibration.set_step_size(step_size)

        results = calibration.launch()
        self._confirm_step_size(step_size)
        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)

    def _confirm_step_size(self, step_size):
        dakota_file = 'dakota.in'
        have_found = False
        with open(dakota_file, 'r') as df:
            for line in df:
                if self._is_step_size_line(line):
                    self.assertAlmostEqual(np.log10(self._parse_step_size(line)), np.log10(step_size))
                    have_found = True
        self.assertTrue(have_found)

    def _is_step_size_line(self, line):
        ss_key = "fd_step_size"
        s_line = self._clean_line(line)
        if len(s_line) > 0:
            return s_line[0] == ss_key
        else:
            return False

    def _clean_line(self, line):
        s_line = line.strip()
        s_line = s_line.split()
        return s_line

    def _parse_step_size(self, line):
        s_line = self._clean_line(line)
        return float(s_line[-1])

    def test_calibration_deactivate_cache(self):
        slope = Parameter("m", 0., 100.)
        parameter_collection = ParameterCollection("one_parameter", slope)

        curve_data = get_goal_data()
        model = PythonModel(my_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.do_not_save_evaluation_cache()
        objective = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)

        results = calibration.launch()
        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
   
    def test_calibration_with_restart_write_restart(self):
        slope = Parameter("m", 0., 1e9, 5.2e8)
        parameter_collection = ParameterCollection("one_parameter", slope)
        curve_data = get_goal_data()
        model = PythonModel(my_function)
        model.add_constants(restart_kill="True")
        calibration = GradientCalibrationStudy(parameter_collection)
        restart_filename = "my_restart_test.rst"
        
        calibration.set_restart_filename(restart_filename)

        objective = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)
        with self.assertRaises(AttributeError):
            #catches desired failure once calibration gets close to solution
            results = calibration.launch()
        old_results = matcal_load("in_progress_results.joblib")    
        old_results_end_obj = old_results.best_total_objective
        restart_idx = len(old_results.total_objective_history)
        model.reset_constants()
        slope = Parameter("m", 0., 1e9, 5.2e8)
        parameter_collection = ParameterCollection("one_parameter", slope)
        calibration = GradientCalibrationStudy(parameter_collection)
        interface_block = calibration.get_interface_block()
        id_line = interface_block.lines["id_interface"]
        id_line_val = interface_block.get_line_value("id_interface")
        id_line_val = int(id_line_val.split("_")[1])
        id_line.set(f"'python_{int(id_line_val)-1}_id'")

        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)
        calibration.restart(restart_filename)
        results = calibration.launch()
        
        with open("dakota.out", "r") as f:
            output = f.read()
        #if the original first value of the objective, is equal to 
        #the value at the current restart, then the restarted calibration
        # is essentially starting over. So something is wrong with restarts
        # even though dakota is restarting. 
        self.assertNotEqual(old_results.total_objective_history[0], 
                               results.total_objective_history[restart_idx])
        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertTrue(f"Reading restart file \'{os.path.abspath(restart_filename)}\'." in output)
        self.assertTrue(f"Restart record    1" in output)

    def test_calibration_with_restart_write_restart_subworkdir(self):
        slope = Parameter("m", 0., 1e9, 5.4e8)
        parameter_collection = ParameterCollection("one_parameter", slope)
        curve_data = get_goal_data()
        model = PythonModel(my_function)
        model.add_constants(restart_kill="True")
        calibration = GradientCalibrationStudy(parameter_collection)
        restart_filename = "my_restart_test.rst"
       
        calibration.set_restart_filename(restart_filename)
        calibration.set_working_directory("test")
        objective = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)
        init_dir = os.getcwd()
        with self.assertRaises(AttributeError):
            #catches desired failure once calibration gets close to solution
            results = calibration.launch()
        os.chdir(init_dir)
        model.reset_constants()
        slope = Parameter("m", 0., 1e9, 5.5e8)
        parameter_collection = ParameterCollection("one_parameter", slope)
        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_working_directory("test")

        calibration.set_core_limit(6)
        restarted_restart_file = os.path.join("test",restart_filename)
        restarted_results_file = os.path.join("test","in_progress_results.joblib")

        calibration.restart(restarted_restart_file, restarted_results_file)
        goal_restart = os.path.abspath(restarted_restart_file)
        results = calibration.launch()
        
        with open(os.path.join("test", "dakota.out"), "r") as f:
            output = f.read()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertTrue(f"Reading restart file \'{goal_restart}\'." in output)
        self.assertTrue(f"Restart record    1" in output)

    def test_user_weighted_calibration(self):
        slope = Parameter("m", 0., 100., 5)
        parameter_collection = ParameterCollection("one_parameter", slope)
        curve_data = convert_dictionary_to_data({"x":[0,1,2,3,4,5,6,7,8], "y":[0,2,4,6,8,5,6,7,8]})
        model = PythonModel(my_function)

        import numpy as np
        def wfun(x_field, target_field, residual):
            import numpy as np
            w = x_field > 5
            return np.multiply(w, residual)
        weighting = UserFunctionWeighting('x', 'y', wfun)
        objective = CurveBasedInterpolatedObjective("x", "y")
        objective.set_metric_function(L1NormMetricFunction())
        objective.set_field_weights( weighting)

        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)

        results = calibration.launch()
        self.assertAlmostEqual(results.outcome["best:m"], 1., delta=1 * self.error_tol)

def _make_random_seed():
    import time
    seed = int(str(time.time()).replace('.', '')[-9:-1])
    return seed

def my_cubic_function(**p):
    import numpy as np
    import time
    x = np.linspace(0, 10, 25)
    y = p['c0']
    y += np.power(p['c1']*x, 1)
    y += np.power(p['c2']*x, 2)
    y += np.power(p['c3']*x, 3)
    def _make_random_seed():
        import time
        seed = int(str(time.time()).replace('.', '')[-9:-1])
        return seed
    seed = _make_random_seed()
    np.random.seed(seed)
    sleep_time = np.random.uniform(0,.5)
    matcal_print_message(f"sleeping: {sleep_time} for {p}")
    time.sleep(sleep_time)
    return {"x": x, "y": y}


class DisorganizedJobReturnPythonTest(MatcalUnitTest):

    def setUp(self):
        super().setUp(__file__)
        self._delta = 1e-6
    
    def test_random_return_full_parallel(self):
        model, objective, calibration = self._cubic_setup()

        goal = {'c0':1.5, 'c1':0, 'c2':8, 'c3': 6.25}
        goal_dict = my_cubic_function(**goal)
        curve_data = convert_dictionary_to_data(goal_dict)

        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)

        results = calibration.launch()
        for name, value in goal.items():
            self.assertAlmostEqual(value, results.outcome[f'best:{name}'], delta=self._delta)

    def test_random_return_subset_parallel(self):
        model, objective, calibration = self._cubic_setup()

        goal = {'c0':1.5, 'c1':3.14159, 'c2':8, 'c3': 6.25}
        goal_dict = my_cubic_function(**goal)
        curve_data = convert_dictionary_to_data(goal_dict)

        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(2)

        results = calibration.launch()
        for name, value in goal.items():
            self.assertAlmostEqual(value, results.outcome[f'best:{name}'], delta=self._delta)

    def test_random_return_subset_weight_parallel(self):
        #NOTE This test failed in a seemingly random manner on 11-7-2022, for git 
        # commit 58b6e59c8628a2c7d237218573bb1d5414cae22c. Not sure why, but it 
        # passed when ran again. Maybe related to the seed setting?
        # Initially failed when ran with all other production tests, 
        # then passed individually, then passed when run as group no code changes between.
        model, objective, calibration = self._cubic_setup()

        goal = {'c0':1.5, 'c1':3.14159, 'c2':8, 'c3': 6.25}
        goal_dict = my_cubic_function(**goal)
        curve_data = convert_dictionary_to_data(goal_dict)

        def my_weight_function(x_field, target_field, residual):
            import numpy as np
            w = x_field > 5
            return np.multiply(w, residual)

        special_weighting = UserFunctionWeighting('x', 'y', my_weight_function)
        objective.set_field_weights(special_weighting)

        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(2)

        results = calibration.launch()
        for name, value in goal.items():
            self.assertAlmostEqual(value, results.outcome[f'best:{name}'], delta=self._delta)


    def _cubic_setup(self):
        import numpy as np
        np.random.seed(_make_random_seed())
        c0 = Parameter('c0', 0, 10, np.random.uniform(1, 3))
        c1 = Parameter('c1', 0, 10, np.random.uniform(2, 4))
        c2 = Parameter('c2', 0, 10, np.random.uniform(7, 9))
        c3 = Parameter('c3', 0, 10, np.random.uniform(5, 7))

        calibration = GradientCalibrationStudy(c0, c1, c2, c3)


        model = PythonModel(my_cubic_function)
        objective = CurveBasedInterpolatedObjective('x', 'y')
        return model,objective, calibration


def two_parameter_function(**param_dict):
    import numpy as np
    def helper_function(b, y):
        return b + y
    x = np.linspace(0, 10, 25)
    y = param_dict['m'] * x
    y = helper_function(param_dict["b"], y)
    return {"x": x, "y": y}

def get_two_parameter_goal_data():
    return convert_dictionary_to_data(two_parameter_function(m=2, b=0))


def my_squared_function(**param_dict):
    import numpy as np
    def helper_function(b, y):
        return b + y
    x = np.linspace(0, 10, 25)
    y = -param_dict['m'] * (x-1)**2
    y = helper_function(param_dict["b"], y)
    return {"x": x, "y": y}


class TwoParameterPythonTest(MatcalUnitTest):
    def setUp(self):
        super().setUp(__file__)
        self.error_tol = 1e-6


    def evaluate_calibration_results_for_method(self, method="nl2sol", 
                                                convergence_tol=1e-12, 
                                                max_iterations=25, 
                                                step_size = 1e-7,
                                                absolute_tolerance=None):
        slope = Parameter("m", 0., 100.)
        intercept = Parameter("b", -5, 5, 0.5+1e-2*np.random.uniform())
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()
        model = PythonModel(two_parameter_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.set_method(method)

        objective = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.set_core_limit(6)
        calibration.set_max_iterations(max_iterations)
        calibration.set_convergence_tolerance(convergence_tol)
        calibration.set_step_size(step_size)
        if absolute_tolerance is not None:
            calibration.set_absolute_convergence_tolerance(absolute_tolerance)
        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)


    def test_calibration_nl2sol(self):
        self.evaluate_calibration_results_for_method("nl2sol")

    def test_calibration_optpp_g_newton(self):
        self.error_tol = 1e-3
        self.evaluate_calibration_results_for_method("optpp_g_newton", 
                                                     max_iterations=25, 
                                                     convergence_tol=1e-10,
                                                     step_size=1e-6)
       
    def test_calibration_nlssol_sqp(self):
        self.evaluate_calibration_results_for_method("nlssol_sqp")

    def test_calibration_npsol_sqp(self):
        self.error_tol = 1e-4
        self.evaluate_calibration_results_for_method("npsol_sqp", convergence_tol=1e-6)
    
    def test_calibration_dot_sqp(self):
        #self.error_tol = 1e-2
        self.evaluate_calibration_results_for_method("dot_sqp", 
                                                     convergence_tol=1e-9, 
                                                     step_size=1e-6,
                                                     max_iterations=30)

    def test_calibration_dot_sqp_inf_norm_metric(self):
        self.error_tol = 1e-2
        slope = Parameter("m", 0., 100.)
        intercept = Parameter("b", -5, 5, 1)
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()

        model = PythonModel(two_parameter_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.set_method("dot_sqp")
        objective = CurveBasedInterpolatedObjective("x", "y")
        import numpy as np
        objective.set_metric_function(NormMetricFunction(np.inf))
        objective2 = CurveBasedInterpolatedObjective("x", "y")
        calibration.add_evaluation_set(model, objective, curve_data)
        calibration.add_evaluation_set(model, objective2, curve_data)
        
        calibration.set_convergence_tolerance(1e-5)
        calibration.set_step_size(1e-5)
        calibration.set_core_limit(6)
        calibration.set_output_verbosity("verbose")
        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)

    def test_calibration_dot_mmfd(self):
        self.error_tol = 1e-2
        self.evaluate_calibration_results_for_method("dot_mmfd", convergence_tol=1e-9,
                                                     step_size=1e-6, max_iterations=50)

    def test_calibration_dot_slp(self):
        self.error_tol = 1e-2
        self.evaluate_calibration_results_for_method("dot_slp", convergence_tol=1e-9,
                                                     step_size=1e-6, max_iterations=50)

    def test_calibration_rol(self):
        self.error_tol = 1e-2
        self.evaluate_calibration_results_for_method("rol", max_iterations=50,
                                                     step_size=1e-6)

    def test_calibration_matcal_absolute_tolerance_conmin_mfd(self):
        self.error_tol = 1e-3
        self.evaluate_calibration_results_for_method(
            "conmin_mfd", absolute_tolerance=1e-8)

    def test_calibration_conmin_mfd(self):
        self.error_tol= 1e-5
        self.evaluate_calibration_results_for_method("conmin_mfd")

    def test_calibration_optpp_q_newton(self):
        self.error_tol=1e-2
        self.evaluate_calibration_results_for_method("optpp_q_newton")

    def test_calibration_two_models_one_objective(self):
        slope = Parameter("m", 0., 100.)
        intercept = Parameter("b", -5, 5, 1)
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()
        squared_values = my_squared_function(m = 2, b = 0)
        squared_data = convert_dictionary_to_data(squared_values)

        model = PythonModel(two_parameter_function)
        squared_model = PythonModel(my_squared_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        curve_objective = CurveBasedInterpolatedObjective("x", "y")

        calibration.add_evaluation_set(model, curve_objective, curve_data)
        calibration.add_evaluation_set(squared_model, curve_objective, squared_data)

        calibration.set_core_limit(6)

        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)

    def test_calibration_two_models_two_objectives_through_add_eval_set(self):
        slope = Parameter("m", 0., 100.)
        intercept = Parameter("b", -5, 5, 1)
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()
        squared_values = my_squared_function(m=2, b=0)
        squared_data = convert_dictionary_to_data(squared_values)

        model = PythonModel(two_parameter_function)
        squared_model = PythonModel(my_squared_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        curve_objective = CurveBasedInterpolatedObjective("x", "y")
        max_objective = Objective("y")
        max_objective.set_qoi_extractors(MaxExtractor("y"))

        calibration.add_evaluation_set(model, curve_objective, curve_data)

        calibration.add_evaluation_set(squared_model, curve_objective, squared_data)
        calibration.add_evaluation_set(squared_model, max_objective, squared_data)


        calibration.set_core_limit(6)

        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)

    def test_calibration_two_models_two_objectives_through_objective_collection(self):
        slope = Parameter("m", 0., 100)
        intercept = Parameter("b", -5, 5, 1)
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()
        squared_values = my_squared_function(m=2, b=0)
        squared_data = convert_dictionary_to_data(squared_values)

        model = PythonModel(two_parameter_function)
        squared_model = PythonModel(my_squared_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        curve_objective = CurveBasedInterpolatedObjective("x", "y")
        max_objective = Objective("y")
        max_objective.set_qoi_extractors(MaxExtractor("y"))

        obj_c = ObjectiveCollection("my objs", curve_objective, max_objective)

        calibration.add_evaluation_set(model, curve_objective, curve_data)

        calibration.add_evaluation_set(squared_model, obj_c, squared_data)

        calibration.set_core_limit(6)

        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)


    def test_calibration_two_models_one_objective_use_threads(self):
        slope = Parameter("m", 0., 100.)
        intercept = Parameter("b", -5, 5, 1)
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()
        squared_values = my_squared_function(m = 2, b = 0)
        squared_data = convert_dictionary_to_data(squared_values)

        model = PythonModel(two_parameter_function)
        squared_model = PythonModel(my_squared_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        curve_objective = CurveBasedInterpolatedObjective("x", "y")

        calibration.add_evaluation_set(model, curve_objective, curve_data)
        calibration.add_evaluation_set(squared_model, curve_objective, squared_data)
        calibration.set_use_threads()
        calibration.set_core_limit(1)
        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)

    def test_calibration_two_models_one_objective_always_use_threads(self):
        slope = Parameter("m", 0., 100.)
        intercept = Parameter("b", -5, 5, 1)
        parameter_collection = ParameterCollection("one_parameter", slope, intercept)

        curve_data = get_two_parameter_goal_data()
        squared_values = my_squared_function(m = 2, b = 0)
        squared_data = convert_dictionary_to_data(squared_values)

        model = PythonModel(two_parameter_function)
        squared_model = PythonModel(my_squared_function)

        calibration = GradientCalibrationStudy(parameter_collection)
        curve_objective = CurveBasedInterpolatedObjective("x", "y")

        calibration.add_evaluation_set(model, curve_objective, curve_data)
        calibration.add_evaluation_set(squared_model, curve_objective, squared_data)
        calibration.set_use_threads(always_use_threads=True)
        calibration.set_core_limit(10)
        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:m"], 2., delta=2 * self.error_tol)
        self.assertAlmostEqual(results.outcome["best:b"], 0, delta=self.error_tol)


def python_model_1(param_1, param_2, state_param_1, state_param_2):
    import numpy as np
    x = np.linspace(0, 1, 100)
    response = param_1*state_param_2+param_2*x*x+state_param_1
    return {'x':x, 'response':response}

def python_model_2(param_1, param_2, state_param_1, state_param_2):
    import numpy as np
    x = np.linspace(0, 1, 100)
    response = param_1*state_param_1*x*x+param_2*x+state_param_2
    return {'x':x, 'response':response}


class MultiModelObjectiveTests(MatcalUnitTest):

    def setUp(self):
        super().setUp(__file__)

    def test_two_models_multiple_states_datasets_and_objectives(self):
        path = self.get_current_files_path(__file__)
        err_tol = .001

        param_1 = Parameter("param_1", 0, 10, 5)  # In MPa
        param_2 = Parameter("param_2", 0, 10, 5)
        parameter_collection = ParameterCollection("one_parameter", param_1, param_2)

        state_11 = State('state_11', state_param_1=1, state_param_2=1)
        state_10 = State('state_10', state_param_1=-1, state_param_2=0)
        state_01 = State('state_01', state_param_1=0, state_param_2=1)
        state_22 = State('state_22', state_param_1=2, state_param_2=-2)
        state_21 = State('state_21', state_param_1=-2, state_param_2=1)
        goal_params = {"param_1":np.sqrt(87), "param_2":np.e}

        mod1_data_state_11 = convert_dictionary_to_data(python_model_1(**goal_params, **state_11.params))
        mod1_data_state_11.set_state(state_11)
        mod1_data_state_10 = convert_dictionary_to_data(python_model_1(**goal_params, **state_10.params))
        mod1_data_state_10.set_state(state_10)
        mod1_data_state_01 = convert_dictionary_to_data(python_model_1(**goal_params, **state_01.params))
        mod1_data_state_01.set_state(state_01)
        mod1_data_state_22 = convert_dictionary_to_data(python_model_1(**goal_params, **state_22.params))
        mod1_data_state_22.set_state(state_22)
        mod1_data_state_21 = convert_dictionary_to_data(python_model_1(**goal_params, **state_21.params))
        mod1_data_state_21.set_state(state_21)

        mod1_dc = DataCollection("mod1", mod1_data_state_11, mod1_data_state_10, mod1_data_state_01, mod1_data_state_22, mod1_data_state_21)
        
        mod2_data_state_11 = convert_dictionary_to_data(python_model_2(**goal_params, **state_11.params))
        mod2_data_state_11.set_state(state_11)
        mod2_data_state_10 = convert_dictionary_to_data(python_model_2(**goal_params, **state_10.params))
        mod2_data_state_10.set_state(state_10)
        mod2_data_state_01 = convert_dictionary_to_data(python_model_2(**goal_params, **state_01.params))
        mod2_data_state_01.set_state(state_01)
        mod2_data_state_22 = convert_dictionary_to_data(python_model_2(**goal_params, **state_22.params))
        mod2_data_state_22.set_state(state_22)
        mod2_data_state_21 = convert_dictionary_to_data(python_model_2(**goal_params, **state_21.params))
        mod2_data_state_21.set_state(state_21)

        mod2_dc = DataCollection("mod2", mod2_data_state_11, mod2_data_state_10, mod2_data_state_01, mod2_data_state_22, mod2_data_state_21)

        model1 = PythonModel(python_model_1)
        model2 = PythonModel(python_model_2)
        

        objective_1 = CurveBasedInterpolatedObjective("x", "response")
        objective_2 = Objective("x", "response")
        objective_2.set_qoi_extractors(MaxExtractor("response"))
        objective_3 = Objective("x", "response")
        objective_3.set_qoi_extractors(MaxExtractor("x"))
        
        objectives = ObjectiveCollection('objectives', objective_1, objective_2, objective_3)

        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.add_evaluation_set(model1, objectives, mod1_dc)

        simple_objective = CurveBasedInterpolatedObjective("x", "response")

        calibration.add_evaluation_set(model2, simple_objective, mod2_dc)
        calibration.set_core_limit(6)
        calibration.set_convergence_tolerance(1e-6)

        results = calibration.launch()

        self.assertAlmostEqual(results.outcome["best:param_1"], goal_params["param_1"], delta=goal_params["param_1"] * err_tol)
        self.assertAlmostEqual(results.outcome["best:param_2"], goal_params["param_2"], delta=goal_params["param_2"] * err_tol)

    def test_lstsq_different_initial_guess(self):
        path = self.get_current_files_path(__file__)
        err_tol = .001

        param_1 = Parameter("param_1", 0, 10, 3)  # In MPa
        param_2 = Parameter("param_2", 0, 10, 7)
        parameter_collection = ParameterCollection("one_parameter", param_1, param_2)

        state_11 = State('state_11', state_param_1=1, state_param_2=1)
        state_10 = State('state_10', state_param_1=-1, state_param_2=0)
        state_01 = State('state_01', state_param_1=0, state_param_2=1)
        state_22 = State('state_22', state_param_1=2, state_param_2=-2)
        state_21 = State('state_21', state_param_1=-2, state_param_2=1)
        goal_params = {"param_1":np.sqrt(87), "param_2":np.e}

        mod1_data_state_11 = convert_dictionary_to_data(python_model_1(**goal_params, **state_11.params))
        mod1_data_state_11.set_state(state_11)
        mod1_data_state_10 = convert_dictionary_to_data(python_model_1(**goal_params, **state_10.params))
        mod1_data_state_10.set_state(state_10)
        mod1_data_state_01 = convert_dictionary_to_data(python_model_1(**goal_params, **state_01.params))
        mod1_data_state_01.set_state(state_01)
        mod1_data_state_22 = convert_dictionary_to_data(python_model_1(**goal_params, **state_22.params))
        mod1_data_state_22.set_state(state_22)
        mod1_data_state_21 = convert_dictionary_to_data(python_model_1(**goal_params, **state_21.params))
        mod1_data_state_21.set_state(state_21)

        mod1_dc = DataCollection("mod1", mod1_data_state_11, mod1_data_state_10, mod1_data_state_01, mod1_data_state_22, mod1_data_state_21)
        
        mod2_data_state_11 = convert_dictionary_to_data(python_model_2(**goal_params, **state_11.params))
        mod2_data_state_11.set_state(state_11)
        mod2_data_state_10 = convert_dictionary_to_data(python_model_2(**goal_params, **state_10.params))
        mod2_data_state_10.set_state(state_10)
        mod2_data_state_01 = convert_dictionary_to_data(python_model_2(**goal_params, **state_01.params))
        mod2_data_state_01.set_state(state_01)
        mod2_data_state_22 = convert_dictionary_to_data(python_model_2(**goal_params, **state_22.params))
        mod2_data_state_22.set_state(state_22)
        mod2_data_state_21 = convert_dictionary_to_data(python_model_2(**goal_params, **state_21.params))
        mod2_data_state_21.set_state(state_21)

        mod2_dc = DataCollection("mod2", mod2_data_state_11, mod2_data_state_10, mod2_data_state_01, mod2_data_state_22, mod2_data_state_21)

        model1 = PythonModel(python_model_1)
        model2 = PythonModel(python_model_2)
        

        objective_1 = CurveBasedInterpolatedObjective("x", "response")
        objective_2 = Objective("x", "response")
        objective_2.set_qoi_extractors(MaxExtractor("response"))
        objective_3 = Objective("x", "response")
        objective_3.set_qoi_extractors(MaxExtractor("x"))
        
        objectives = ObjectiveCollection('objectives', objective_1, objective_2, objective_3)

        calibration = GradientCalibrationStudy(parameter_collection)
        calibration.add_evaluation_set(model1, objectives, mod1_dc)

        simple_objective = CurveBasedInterpolatedObjective("x", "response")

        calibration.add_evaluation_set(model2, simple_objective, mod2_dc)
        calibration.set_core_limit(6)
        calibration.set_convergence_tolerance(1e-6)

        results = calibration.launch()
        self.assertAlmostEqual(results.outcome["best:param_1"], goal_params["param_1"], delta=goal_params["param_1"] * err_tol)
        self.assertAlmostEqual(results.outcome['best:param_2'], goal_params["param_2"], delta=goal_params["param_2"] * err_tol)
