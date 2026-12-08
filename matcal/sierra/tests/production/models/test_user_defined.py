"""Production tests for UserDefinedSierraModel (matcal/sierra/models/base.py):
user-supplied aria and adagio models and studies that use them."""
import os
import shutil

import numpy as np
import pytest

import matcal as mc
from matcal.core.data_importer import FileData
from matcal.core.objective import CurveBasedInterpolatedObjective
from matcal.core.parameter_studies import ParameterStudy
from matcal.core.parameters import Parameter, ParameterCollection
from matcal.core.state import SolitaryState
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest
from matcal.sierra.models import UserDefinedSierraModel
from matcal.sierra.tests.production.models.model_production_tests_base import (
    SET_PLATFORM_OPTIONS,
)
from matcal.sierra.tests.sierra_sm_models_for_tests import (
    UniaxialStressMaterialPointModelForTests,
    UserDefinedSierraModelForTests,
)
from matcal.sierra.tests.utilities import (
    TEST_SUPPORT_FILES_FOLDER,
    replace_string_in_file,
)


class TestUserDefinedSierraModel(MatcalUnitTest, UserDefinedSierraModelForTests):

    def setUp(self):
        super().setUp(__file__)
    
    @pytest.mark.platform_smoke
    def test_aria_user_model(self):
        test_support_dir= os.path.join(TEST_SUPPORT_FILES_FOLDER,
                                     "user_defined_model_tests")
        goal = FileData(os.path.join(test_support_dir, "user_defined_model_goal.csv"))
        input_file =os.path.join(test_support_dir, "conductivity.i")
        mesh_file = "square.g"
        mesh_file = os.path.join(test_support_dir, mesh_file)
        model = UserDefinedSierraModel('aria', input_file, mesh_file)
        model.set_number_of_cores(2)
        model.continue_when_simulation_fails()
        SET_PLATFORM_OPTIONS(model)
        state = SolitaryState()
        results = model.run(state, ParameterCollection("test", Parameter("K", 0, 5, 1)))
        self.assert_close_arrays(goal, results.results_data)

    def test_simulation_fails_half_the_time_complete_the_study(self):
        test_support_dir= os.path.join(TEST_SUPPORT_FILES_FOLDER,
                                     "user_defined_model_tests")
        goal_pass = FileData(os.path.join(test_support_dir, "user_defined_model_goal.csv"))
        input_file =os.path.join(test_support_dir, "conductivity.i")
        mesh_file = "square.g"
        mesh_file = os.path.join(test_support_dir, mesh_file)
        model = UserDefinedSierraModel('aria', input_file, mesh_file)
        model.continue_when_simulation_fails()
        obj = CurveBasedInterpolatedObjective('time', 'temperature')
        p = Parameter('K', -1, 1)
        study = ParameterStudy(p)
        study.add_evaluation_set(model,obj, goal_pass)
        study.add_parameter_evaluation(K=1)
        study.add_parameter_evaluation(K=-.1)
        study.add_parameter_evaluation(K=1)
        study.add_parameter_evaluation(K=-.1)
        study.set_core_limit(4)
        results = study.launch()
        sim_hist = results.simulation_history[model.name][goal_pass.state]
        failure_default = {'time':np.linspace(-1, 1, 20), 'temperature':np.linspace(-1, 1, 20)}
        for i, model_results in enumerate(sim_hist):
            if i%2 == 0:
                current_goal = goal_pass
            else:
                current_goal = failure_default
            for name in ['time', 'temperature']:
                self.assert_close_arrays(current_goal[name], model_results[name])

    def test_create_user_supplied_simulation_user_specified_filename_and_file_type(self):
        model_generator = UniaxialStressMaterialPointModelForTests()
        model = model_generator.init_model(plasticity=True)
        bc_data = model_generator.boundary_condition_data_sets[-1]
        model.add_boundary_condition_data(bc_data)
        state_name = bc_data.state_names[-1]
        state = bc_data.states[state_name]
        model.set_name("test_model")
        model.set_number_of_time_steps(50)
        results_gold = model.run(state, model_generator.get_material_parameter_collection())

        target_dir = model.get_target_dir_name(state)
        input_name = os.path.join(target_dir, "test_model.aprepro.i")
        mesh_name = os.path.join(target_dir, "test_model.g")
        user_out_filename = "sim_out.dat"
        replace_string_in_file(input_name, "results.csv", user_out_filename)
        model = UserDefinedSierraModel('adagio', input_name, mesh_name)
        model.set_results_filename(user_out_filename, file_type="csv")
        SET_PLATFORM_OPTIONS(model)
        def_state = SolitaryState()
        results = model.run(def_state, model_generator.get_material_parameter_collection())
        self.assert_close_arrays(results_gold.results_data, results.results_data)


class TestUserModels(MatcalUnitTest):

    def setUp(self):
        super().setUp(__file__)

    def test_aria_user_model_calibration(self):
        test_support_dir= os.path.join(TEST_SUPPORT_FILES_FOLDER,
                                     "user_defined_model_tests")
        goal_data = mc.FileData(os.path.join(test_support_dir, "user_defined_model_goal.csv"))
        input_file =os.path.join(test_support_dir, "conductivity.i")
        mesh_file = "square.g"
        mesh_file = os.path.join(test_support_dir, mesh_file)
        model = UserDefinedSierraModel('aria', input_file, mesh_file)
        model.continue_when_simulation_fails()
        SET_PLATFORM_OPTIONS(model)
        conductivity = mc.Parameter("K", 0, 5, 2.5)
        
        study = mc.GradientCalibrationStudy(conductivity)
        study.set_core_limit(32)
        objective= mc.CurveBasedInterpolatedObjective("time", "temperature")
        study.add_evaluation_set(model, objective, goal_data)

        results = study.launch()

        goal_conductivity = 1.0
        self.assertAlmostEqual(results.outcome["best:K"], goal_conductivity,
                               delta=goal_conductivity * 1e-4)

    def redundant_consider_removing_test_adagio_user_model_calibration(self):
        model_generator = UniaxialStressMaterialPointModelForTests()
        model = model_generator.init_model(plasticity=True)
        bc_data = model_generator.boundary_condition_data_sets[-1]
        model.add_boundary_condition_data(bc_data)
        state_name = bc_data.state_names[-1]
        state = bc_data.states[state_name]
        model.set_name("test_model")
        model.set_number_of_time_steps(50)
        pc = model_generator.get_material_parameter_collection()
        results_gold = model.run(state, pc)
        target_dir = model.get_target_dir_name(state)
        input_name = os.path.join(target_dir, "test_model.aprepro.i")
        replace_string_in_file(input_name, 
                               "yield stress = 250000000", 
                               "yield stress = {yield_stress}")
        mesh_name = "test_model.g"
        mesh_name_path = os.path.join(target_dir, mesh_name)
        shutil.copyfile(mesh_name_path, mesh_name)

        model = UserDefinedSierraModel('adagio', input_name, mesh_name)
        SET_PLATFORM_OPTIONS(model)

        yield_stress = mc.Parameter("yield_stress", 50e6, 600e6, 100e6)
        study = mc.GradientCalibrationStudy(yield_stress)
        objective = mc.CurveBasedInterpolatedObjective("true_strain", "true_stress")
        study.set_core_limit(32)
        study.add_evaluation_set(model, objective, results_gold.results_data)
        results = study.launch()
        goal_yield_stress = pc.get_current_value_dict()["yield_stress"]
        self.assertAlmostEqual(results.outcome["best:yield_stress"], 
                               goal_yield_stress, delta=goal_yield_stress*1e-6)
