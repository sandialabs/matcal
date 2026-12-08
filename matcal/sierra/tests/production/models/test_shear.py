"""Production tests for matcal/sierra/models/shear.py."""
from matcal.sierra.tests.production.models.model_production_tests_base import (
    SET_PLATFORM_OPTIONS,
    MatcalGeneratedModelProductionTestsBase,
)
from matcal.sierra.tests.sierra_sm_models_for_tests import (
    SolidBarTorsionModelForTests,
    TopHatShearModelForTests,
)


class TopHatShearModelProductionTests(TopHatShearModelForTests, 
                                      MatcalGeneratedModelProductionTestsBase.CommonTests):
    
    _default_output_field_names = ["time", "displacement", "load" ]

    _coupled_output_field_names = ["low_temperature", "med_temperature", "high_temperature" ]

    def setup_model(self, coupled=False):
        model = self.init_model(plasticity=True, coupled=coupled)                
        model.set_number_of_cores(16)
        model.set_number_of_time_steps(100)
        SET_PLATFORM_OPTIONS(model)
        return model 
    
    def test_self_contact(self):
        model = self.setup_model(coupled=False)  
        model.activate_exodus_output()
        model.use_under_integrated_element()
        model.activate_self_contact()
        for bc_dc in self.boundary_condition_data_sets:
            model.reset_boundary_condition_data()
            model.add_boundary_condition_data(bc_dc)
            for state in bc_dc:
                self._run_model_check_input(model, state)


class SolidBarTorsionModelProductionTests(SolidBarTorsionModelForTests, 
                                          MatcalGeneratedModelProductionTestsBase.CommonTests):
    
    _default_output_field_names = ["time", "applied_rotation", "grip_rotation", "torque" ]

    _coupled_output_field_names = ["low_temperature", "med_temperature", "high_temperature" ]

    def setup_model(self, coupled=False):
        model = self.init_model(plasticity=True, coupled=coupled)                
        model.set_number_of_time_steps(100)
        model.set_number_of_cores(16)
        SET_PLATFORM_OPTIONS(model)

        return model 
