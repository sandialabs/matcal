"""Production tests for matcal/sierra/models/tension.py."""
import os
from abc import ABC, abstractmethod

import numpy as np

from matcal.full_field.data_importer import FieldSeriesData
from matcal.sierra.tests.production.models.model_production_tests_base import (
    SET_PLATFORM_OPTIONS,
    MatcalGeneratedModelProductionTestsBase,
)
from matcal.sierra.tests.sierra_sm_models_for_tests import (
    RectangularUniaxialTensionModelForTests,
    RoundNotchedTensionModelForTests,
    RoundUniaxialTensionModelForTests,
)


class UniaxialTensionModelProductionTestsBase(ABC):
    def __init__():
        pass
    class CommonTests(MatcalGeneratedModelProductionTestsBase.CommonTests):

        _default_output_field_names = ["time", "displacement", "load", "engineering_strain", 
                                   "engineering_stress", "z_contraction", "x_contraction"]

        _coupled_output_field_names = ["low_temperature", "med_temperature", "high_temperature" ]

        def setup_model(self, coupled=False):
            model = self.init_model(plasticity=True, coupled=coupled)
            if not coupled:
                model.add_constants(coupling="uncoupled")
            model.set_number_of_cores(16)
            model.set_number_of_time_steps(100)
            SET_PLATFORM_OPTIONS(model)
            return model 

        @abstractmethod
        def _additional_geo_params(self):
            """"""

        def test_basic_under_integrated_full_field_output(self):
                model = self.setup_model(coupled=False)  
                model.use_under_integrated_element()
                model.activate_full_field_data_output(0.1*0.0254, 0.25*0.0254) 
                for bc_dc in self.boundary_condition_data_sets:
                    model.reset_boundary_condition_data()
                    model.add_boundary_condition_data(bc_dc)
                    for state in bc_dc.states.values():
                        self._run_model_and_check_results(model, state)
                        ff_data = FieldSeriesData(f"{model.name}/{state.name}/results/full_field_results.e")
                        for field_name in self._default_output_field_names:
                            self.assertTrue(field_name in ff_data.field_names)
                        self.assertTrue("displacement_x" in ff_data.field_names)
                        self.assertTrue("displacement_y" in ff_data.field_names)
                        self.assertTrue("displacement_z" in ff_data.field_names)
                        len_coords = len(ff_data.spatial_coords[:,0])
                        self.assertTrue(len_coords > 0)
                        self.assertTrue(np.all(ff_data.spatial_coords[:,0] <= 0.1*0.0254))
                        self.assertTrue(np.all(ff_data.spatial_coords[:,1] <= 0.25*0.0254))
                        break
                    break


class RectangularUniaxialTensionModelProductionTests(
    UniaxialTensionModelProductionTestsBase.CommonTests, 
    RectangularUniaxialTensionModelForTests):
    """"""

    def test_coupled_death(self):
        model = self.setup_model(coupled=True)
        bc_dc = self.boundary_condition_data_sets[0]
        model.add_boundary_condition_data(bc_dc)
        model.activate_exodus_output()
        model.add_element_output_variable("eqps")
        model.add_element_output_variable("eqdot")
        model.activate_element_death("eqps", 0.01)
        model.activate_implicit_dynamics()
        for state in bc_dc.states.values():
            if "temperature" in state.params:
                self._run_model_and_check_results(model, state)
            else:
                with self.assertRaises(model.InputError):
                    self._run_model_and_check_results(model, state)
            break

    def test_coupled_death_composite_tet(self):
        model = self.setup_model(coupled=True)
        bc_dc = self.boundary_condition_data_sets[0]
        model.add_boundary_condition_data(bc_dc)
        model.activate_exodus_output()
        model.add_element_output_variable("eqps")
        model.add_element_output_variable("eqdot")
        model.activate_element_death("eqps", 0.01)
        model.use_composite_tet_element()
        model.activate_implicit_dynamics()
        for state in bc_dc.states.values():
            if "temperature" in state.params:
                self._run_model_and_check_results(model, state)
            else:
                with self.assertRaises(model.InputError):
                    self._run_model_and_check_results(model, state)
            break

    def test_coupled(self):
        model = self.setup_model(coupled=True)
        bc_dc = self.boundary_condition_data_sets[0]
        model.add_boundary_condition_data(bc_dc)
        model.activate_exodus_output()
        model.add_element_output_variable("eqps")
        model.add_element_output_variable("eqdot")

        for state in bc_dc.states.values():
            if "temperature" in state.params:
                self._run_model_check_input(model, state)
            else:
                with self.assertRaises(model.InputError):
                    self._run_model_check_input(model, state)

    def test_basic_nonlocal_death(self):
        model = self.setup_model(coupled=False)
        bc_dc = self.boundary_condition_data_sets[0]
        model.add_boundary_condition_data(bc_dc)
        model.activate_exodus_output()
        model.add_element_output_variable("eqps")
        model.add_element_output_variable("eqdot")
        model.activate_element_death("eqps", critical_value=0.01, 
                nonlocal_radius=self.geo_params["element_size"])

        model.activate_implicit_dynamics()
        for state in bc_dc.states.values():
            self._run_model_and_check_results(model, state)
            break


class RoundUniaxialTensionModelProductionTests(UniaxialTensionModelProductionTestsBase.CommonTests, 
                                               RoundUniaxialTensionModelForTests):
    """"""


class RoundNotchedTensionModelProductionTests(RoundNotchedTensionModelForTests, 
                                              MatcalGeneratedModelProductionTestsBase.CommonTests):

    _default_output_field_names = ["time", "displacement", "load", 
                                   "engineering_strain", "engineering_stress" ]

    _coupled_output_field_names = ["low_temperature", "med_temperature", "high_temperature" ]

    def setup_model(self, coupled=False):
        model = self.init_model(plasticity=True, coupled=coupled)                
        model.set_number_of_cores(16)
        model.set_number_of_time_steps(100)
        SET_PLATFORM_OPTIONS(model)
        return model 

    def test_basic_under_integrated_full_field_output(self):
            model = self.setup_model(coupled=False)  
            model.use_under_integrated_element()
            model.activate_full_field_data_output(0.1*0.0254, 0.25*0.0254) 
            for bc_dc in self.boundary_condition_data_sets:
                model.reset_boundary_condition_data()
                model.add_boundary_condition_data(bc_dc)
                for state in bc_dc.states.values():
                    self._run_model_and_check_results(model, state)
                    ff_data = FieldSeriesData(f"{model.name}/{state.name}/results/full_field_results.e")
                    for field_name in self._default_output_field_names:
                        self.assertTrue(field_name in ff_data.field_names)
                    self.assertTrue("displacement_x" in ff_data.field_names)
                    self.assertTrue("displacement_y" in ff_data.field_names)
                    self.assertTrue("displacement_z" in ff_data.field_names)
                    len_coords = len(ff_data.spatial_coords[:,0])
                    self.assertTrue(len_coords > 0)
                    self.assertTrue(np.all(ff_data.spatial_coords[:,0] <= 0.1*0.0254))
                    self.assertTrue(np.all(ff_data.spatial_coords[:,1] <= 0.25*0.0254))
                    break
                break

    def test_basic_single_core(self):
        model = self.setup_model(coupled=False)
        bc_dc = self.boundary_condition_data_sets[0]
        model.add_boundary_condition_data(bc_dc)
        model.activate_exodus_output()
        model.add_element_output_variable("eqdot")
        model.set_number_of_cores(1)

        for state in bc_dc.states.values():
            self._run_model_and_check_results(model, state)
            run_dir = model.get_target_dir_name(state)
            exodus_results_dir = os.path.join(run_dir, "results")
            self.assertTrue(os.path.exists(exodus_results_dir))
            break
