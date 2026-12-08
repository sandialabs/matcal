"""Shared base for the SIERRA standard-model production tests.

The base test case is nested in a holder class so that test discovery does not
collect it. Concrete test classes live in ``test_<model module>.py`` next to
this file, mirroring ``matcal/sierra/models``.
"""
import inspect
import os
from abc import ABC, abstractmethod, abstractproperty

import pytest

from matcal.core.data import DataCollection
from matcal.core.objective import (
    CurveBasedInterpolatedObjective,
    ObjectiveCollection,
    ObjectiveSet,
)
from matcal.core.tests.MatcalUnitTest import MatcalUnitTest
from matcal.sierra.tests.platform_options import (
    matcal_test_platform_options_function_identifier,
)

SET_PLATFORM_OPTIONS = matcal_test_platform_options_function_identifier.identify()


class MatcalGeneratedModelProductionTestsBase(ABC):

    def __init__():
        pass

    class CommonTests(MatcalUnitTest):
        @abstractproperty
        def _default_output_field_names(self):
            """"""

        @abstractproperty
        def _coupled_output_field_names(self):
            """"""

        def _check_results_data(self, results_data, model, check_objective):
            for field_name in self._default_output_field_names:
                self.assertTrue(field_name in results_data.field_names)

            if model.coupling != "uncoupled" and model.coupling is not None:
                for field_name in self._coupled_output_field_names:
                    self.assertTrue(field_name in results_data.field_names)

            self.assertTrue(len(results_data["time"]) > 0)
            if model.failure == "local" or model.failure == "nonlocal":
                load_field = "load"
                if "torque" in results_data.field_names:
                    load_field = "torque"

                self.assertAlmostEqual(results_data[load_field][-1], 0, places=2)
            else:
                try:
                    #remove after all models convert to the new model setup
                    self.assertAlmostEqual(results_data["time"][-1], model._time_inputs["end_time"])
                except AttributeError:
                    self.assertAlmostEqual(results_data["time"][-1], 
                        model.input_file.solid_mechanics_procedure._termination_time)
                
            if(check_objective):
                self._check_objectives(results_data)
        
        @abstractmethod
        def setup_model(self, coupled=False):
            """"""

        def setUp(self):
            super().setUp(inspect.getfile(type(self)))

        def _run_model_check_input(self, model, state):
            results = model.run_check_input(state, self.get_material_parameter_collection())
            self.assertEqual(results.return_code, 0)
            self.assertEqual(results.results_data, None)

        def _run_model_and_check_results(self, model, state, check_objective=False):
            results = model.run(state, self.get_material_parameter_collection())
            self._check_results_data(results.results_data, model, check_objective)

        def _check_objectives(self, results_data):
            gold_data = self._get_gold_data()
            gold_data.set_state(results_data.state)
            gold_data_collection = DataCollection("gold data", gold_data)
            data_collection = DataCollection("test data", results_data)
            field_names = results_data.field_names
            field_names.remove("time")
            obj = CurveBasedInterpolatedObjective("time", *field_names)
            obj.set_name("test_obj")
            obj_set = ObjectiveSet(ObjectiveCollection('obj', obj), gold_data_collection,
                                    gold_data_collection.states)

            results = obj_set.calculate_objective_set_results(data_collection)
            for obj_results in results[0]["test_obj"].objectives.values():
                for obj_result in obj_results:
                    for field in obj_result.field_names:
                        self.assertAlmostEqual(0, obj_result[field][0], places=2)

        def test_basic_under_integrated_element(self, only_exodus=False):
                model = self.setup_model(coupled=False)  
                model.use_under_integrated_element()
                for bc_dc in self.boundary_condition_data_sets:
                    model.reset_boundary_condition_data()
                    model.add_boundary_condition_data(bc_dc)
                    for state in bc_dc.states.values():
                        self._run_model_and_check_results(model, state)
                        run_dir = model.get_target_dir_name(state)
                        exodus_results_dir = os.path.join(run_dir, "results")
                        if only_exodus:
                            self.assertTrue(os.path.exists(exodus_results_dir)) 
                        else:
                            self.assertTrue(not os.path.exists(exodus_results_dir)) 
                            self.assertTrue(os.path.exists(exodus_results_dir+".csv"))

        def test_basic(self):
            model = self.setup_model(coupled=False)
            bc_dc = self.boundary_condition_data_sets[0]
            model.add_boundary_condition_data(bc_dc)
            for state in bc_dc.states.values():
                self._run_model_check_input(model, state)

        def test_basic_composite_tet(self):
            model = self.setup_model(coupled=False)
            bc_dc = self.boundary_condition_data_sets[0]
            model.add_boundary_condition_data(bc_dc)
            model.use_composite_tet_element()
            for state in bc_dc.states.values():
                self._run_model_check_input(model, state)

        def test_basic_death(self):
            model = self.setup_model(coupled=False)
            bc_dc = self.boundary_condition_data_sets[0]
            model.add_boundary_condition_data(bc_dc)
            model.activate_exodus_output()
            model.add_element_output_variable("eqps")
            model.add_element_output_variable("eqdot")
            model.activate_element_death("eqps", critical_value=0.01)
            try:
                model.activate_implicit_dynamics()
            except AttributeError:
                pass

            for state in bc_dc.states.values():
                self._run_model_check_input(model, state)
                break

        @pytest.mark.platform_smoke
        def test_coupled_under_integrated_element(self):
            model = self.setup_model(coupled=True)
            bc_dc = self.boundary_condition_data_sets[0]
            model.add_boundary_condition_data(bc_dc)
            model.activate_exodus_output()
            model.add_element_output_variable("eqps")
            model.add_element_output_variable("eqdot")
            model.use_under_integrated_element()
        
            for state in bc_dc.states.values():
                if "temperature" in state.params or "temperature" in model.get_model_constants():
                    self._run_model_and_check_results(model, state, check_objective=True)
                else:
                    with self.assertRaises(RuntimeError):
                        self._run_model_and_check_results(model, state)
                break

        def test_adiabatic(self):
            model = self.setup_model()
            bc_dc = self.boundary_condition_data_sets[0]
            model.add_boundary_condition_data(bc_dc)
            model.activate_exodus_output()
            model.add_element_output_variable("eqdot")
            model.add_constants(displacement_rate=10, coupling='adiabatic')
            model.activate_thermal_coupling()
            model.activate_element_death("eqps", 0.01)
            model.use_under_integrated_element()
            for state in bc_dc.states.values():
                if "temperature" in state.params:
                    self._run_model_and_check_results(model, state)
                else:
                    with self.assertRaises(RuntimeError):
                        self._run_model_and_check_results(model, state)
                break

        def test_minimum_time_step(self):
            model = self.setup_model()
            model.add_boundary_condition_data(self.boundary_condition_data_sets[0])
            try:
                model.set_minimum_timestep(1e-2)
                model.set_number_of_time_steps(10000)
                for state in self.boundary_condition_data_sets[0].states.values():
                    results = model.run(state, self.get_material_parameter_collection())
                    break
                model_log_file = os.path.join(model.get_target_dir_name(state), 
                    f"{model.name}.log")
                with open(model_log_file, "r") as f:
                    file_contents = f.read()
                    self.assertIn("terminate global timestep < 0.01", file_contents)
                    self.assertIn("SIERRA termination reason: User solution termination criteria", 
                        file_contents)
            except AttributeError:
                pass
