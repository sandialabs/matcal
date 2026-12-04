"""
This module contains MatCal's interface to Dakota's local calibration methods.
"""
import math
from dataclasses import replace
from numbers import Real

from matcal.core.logger import initialize_matcal_logger
from matcal.core.utilities import (
    check_item_is_correct_type,
    check_value_is_positive_integer,
    check_value_is_positive_real,
    check_value_is_real_between_values,
)
from matcal.dakota.dakota_studies import DakotaCalibrationStudyBase
from matcal.dakota.gradient_convergence import (
    ROL_INITIAL_RADIUS,
    ROL_OPTIONS_FILENAME,
    ConvergenceSettings,
    MatCalConvergenceMonitor,
    dakota_setting_lines,
    keywords_to_remove,
    matcal_checked_settings,
    method_specific_lines,
    rol_options_xml,
)
from matcal.dakota.input_file_writer import (
    DakGradientKeys,
    DakMethodKeys,
    DakotaCalibrationFile,
    GeneralGradientMethodType,
    GeneralNongradientMethodType,
    GradientResponseBlock,
    LeastSquaresResponseBlock,
    NongradientResponseBlock,
    NumericalGradientBlock,
    dakota_response_identifier,
    method_type_defaults_identifier,
)

logger = initialize_matcal_logger(__name__)


class _LeastSquaresMethodKeys():
    nl2sol = "nl2sol"
    optpp_g_newton = "optpp_g_newton"
    nlssol_sqp = "nlssol_sqp"


dakota_response_identifier.register(_LeastSquaresMethodKeys.nl2sol, 
                                    LeastSquaresResponseBlock)
dakota_response_identifier.register(_LeastSquaresMethodKeys.optpp_g_newton, 
                                    LeastSquaresResponseBlock)
dakota_response_identifier.register(_LeastSquaresMethodKeys.nlssol_sqp, 
                                    LeastSquaresResponseBlock)


class _GradientMethodKeys():
    npsol_sqp = "npsol_sqp"
    dot_mmfd = "dot_mmfd"
    dot_slp = "dot_slp"
    dot_sqp = "dot_sqp"
    conmin_mfd = "conmin_mfd"
    optpp_q_newton = "optpp_q_newton"
    optpp_fd_newton = "optpp_fd_newton"
    optpp_cg = "optpp_cg"
    rol = "rol"


dakota_response_identifier.register(_GradientMethodKeys.npsol_sqp, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.dot_mmfd, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.dot_slp, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.dot_sqp, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.conmin_mfd, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.optpp_q_newton, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.optpp_fd_newton, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.optpp_cg, 
                                    GradientResponseBlock)
dakota_response_identifier.register(_GradientMethodKeys.rol, 
                                    GradientResponseBlock)


_STEP_SIZE_LIMITS = (1e-9, 1e-1)
_DEFAULT_STEP_SIZE = NumericalGradientBlock.default_values[DakGradientKeys.fd_step_size]
_STEP_SIZE_TYPES = ("relative", "absolute", "bounds")
_BOUNDS_STEP_SIZE_TYPE = "bounds"
_STEP_SIZE_TYPE_INDEX = 2
_FINITE_DIFFERENCE_INTERVALS = ("forward", "central")


def _write_text_file(filename: str, text: str) -> None:
    with open(filename, "w") as file_handle:
        file_handle.write(text)


class _GradientDakotaFile(DakotaCalibrationFile):
    _method_class = GeneralGradientMethodType

    least_squares_methods = [_LeastSquaresMethodKeys.nl2sol, 
                             _LeastSquaresMethodKeys.optpp_g_newton,
                             _LeastSquaresMethodKeys.nlssol_sqp]
    
    gradient_methods = [_GradientMethodKeys.npsol_sqp,
                        _GradientMethodKeys.dot_mmfd,
                        _GradientMethodKeys.dot_slp, 
                        _GradientMethodKeys.dot_sqp,
                        _GradientMethodKeys.conmin_mfd, 
                        _GradientMethodKeys.optpp_q_newton,
                        _GradientMethodKeys.optpp_fd_newton,
                        _GradientMethodKeys.optpp_cg,
                        _GradientMethodKeys.rol]

    valid_methods = least_squares_methods+gradient_methods

    def __init__(self, *args, **kwargs):
        self._convergence_settings = ConvergenceSettings()
        super().__init__(*args, **kwargs)
        self.set_method(_LeastSquaresMethodKeys.nl2sol)
    
    def set_method(self, method_name):
        """
        Sets the Dakota gradient based method to be used by the study. The default method is a least squares method 
        "nl2sol". Other least squares methods include "optpp_g_newton" and "nlssol_sqp". 

        Optionally, gradient based methods that operate on objective functions can be chosen which is recommended 
        for problems with large numbers of residuals such as some full-field interpolation objective. 
        These methods include "npsol_sqp", "dot_sqp", "optpp_q_newton", "conmin_mfd" and "rol". 

        Some gradient methods that use an objective that are available but not recommended included 
        "dot_slp", "dot_mmfd", and  "optpp_fd_newton". These performed poorly on our production level tests, so 
        the other methods are recommended unless you have a specific case where these are required.

        "optpp_cg" (nonlinear conjugate gradient) does not support bounds and
        can only be used when every parameter has the bounds -np.inf and
        np.inf.

        Convergence settings made before or after this call apply to the
        chosen method. See :class:`~matcal.dakota.local_calibration_studies.GradientCalibrationStudy`
        for how each setting is handled per method.

        .. note::
            "npsol_sqp", "nlssol_sqp" and the "dot_*" methods are licensed
            solvers that are only available in Dakota builds that include them.

        :param method_name: the Dakota method keyword.
        :type method_name: str
        :raises ValueError: if the method is not a supported gradient method.
        """
        self._set_method(method_name)
        self._apply_convergence_settings()

    def set_convergence_tolerance(self, value: float) -> None:
        """
        Set the relative convergence tolerance: the calibration stops when the
        relative drop in the total objective between iterates is at most this
        value. A value greater than 0.0 and less than 1.0 is expected. The
        default is 1e-3.

        :param value: the relative convergence tolerance
        :type value: float
        :raises TypeError: if the value is not a real number.
        :raises ValueError: if the value is not between 0 and 1.
        """
        check_value_is_real_between_values(value, 0, 1.0, "value")
        self._update_convergence_settings(relative=value)

    def set_absolute_convergence_tolerance(self, value: float) -> None:
        """
        Set the absolute convergence tolerance: the calibration stops when the
        total objective is at most this value. Not set by default.

        :param value: the absolute convergence tolerance
        :type value: float
        :raises TypeError: if the value is not a real number.
        :raises ValueError: if the value is not positive.
        """
        check_value_is_positive_real(value, "value")
        self._update_convergence_settings(absolute=value)

    def set_variable_tolerance(self, value: float) -> None:
        """
        Set the variable convergence tolerance: the calibration stops when no
        parameter, scaled to its bounds, changes by more than this value
        between iterates. A value greater than 0.0 and less than 1.0 is
        expected. Not set by default. Parameters with an infinite bound are
        not scaled, so their change is measured in their own units.

        :param value: the variable convergence tolerance
        :type value: float
        :raises TypeError: if the value is not a real number.
        :raises ValueError: if the value is not between 0 and 1.
        """
        check_value_is_real_between_values(value, 0, 1.0, "value")
        self._update_convergence_settings(variable=value)

    def set_max_function_evaluations(self, value: int) -> None:
        """
        Set the maximum number of function evaluations. The default is 1000.

        :param value: the maximum number of function evaluations
        :type value: int
        :raises TypeError: if the value is not an integer.
        :raises ValueError: if the value is not positive.
        """
        check_value_is_positive_integer(value, "value")
        self._update_convergence_settings(max_function_evaluations=value)

    def get_convergence_settings(self) -> ConvergenceSettings:
        """
        :return: a copy of the study's convergence settings.
        :rtype: :class:`~matcal.dakota.gradient_convergence.ConvergenceSettings`
        """
        return replace(self._convergence_settings)

    def _update_convergence_settings(self, **settings: float) -> None:
        self._convergence_settings = replace(self._convergence_settings, **settings)
        self._apply_convergence_settings()

    def _apply_convergence_settings(self) -> None:
        method_type_block = self.get_method_type_block()
        method = method_type_block.name
        removed = keywords_to_remove(method, self._convergence_settings)
        for keyword in removed:
            method_type_block.lines.pop(keyword, None)
        self._restore_default_lines(method_type_block, removed)
        lines = {**dakota_setting_lines(method, self._convergence_settings),
                 **method_specific_lines(method)}
        for keyword, value in lines.items():
            self.set_method_type_block_line(keyword, value)

    def _restore_default_lines(self, method_type_block, removed: set[str]) -> None:
        missing_defaults = {keyword: value for keyword, value
                            in self._method_class.default_values.items()
                            if keyword not in method_type_block.lines
                            and keyword not in removed}
        method_type_block.add_lines_from_dictionary(missing_defaults)

    def _create_convergence_monitor(self) -> MatCalConvergenceMonitor | None:
        method = self.get_method_type_block().name
        checked = matcal_checked_settings(method, self._convergence_settings)
        return MatCalConvergenceMonitor(checked) if checked.is_active() else None

    def get_gradient_block(self):
        response_block = self.get_response_block()
        return  response_block.get_subblock(NumericalGradientBlock.type)
    
    def set_step_size(
        self,
        value: Real = _DEFAULT_STEP_SIZE,
    ) -> None:
        """
        Sets the finite difference step size for the gradient calculations.
        The default is a relative step of 5e-5. Because MatCal enables Dakota
        variable scaling, a relative step applies to the parameter value
        scaled to its bounds. Parameters with an infinite bound are not
        scaled, so a relative step applies to their raw value and is small
        for values near zero; consider an "absolute" step type for them.

        :param value: the desired step size, between 1e-9 and 0.1.
        :type value: float
        :raises TypeError: if the step size is not a real number.
        :raises ValueError: if the step size is outside the allowed range.
        """
        check_value_is_real_between_values(value, *_STEP_SIZE_LIMITS, "step size")
        gradient_block = self.get_gradient_block()
        gradient_block.get_line(DakGradientKeys.fd_step_size).set(value)

    def set_finite_difference_interval(self, interval: str) -> None:
        """
        Set the finite difference stencil for the gradients: "forward" (the
        default) or "central". Central differences cost one more evaluation
        per parameter for each gradient but are much more accurate near the
        minimum; they are recommended for the "dot_*" and "conmin_mfd" methods,
        which can stall with forward differences.

        :param interval: "forward" or "central".
        :type interval: str
        :raises TypeError: if the interval is not a string.
        :raises ValueError: if the interval is not a valid option.
        """
        check_item_is_correct_type(interval, str, "interval")
        if interval not in _FINITE_DIFFERENCE_INTERVALS:
            valid_intervals = ", ".join(_FINITE_DIFFERENCE_INTERVALS)
            raise ValueError(f"Invalid finite difference interval \"{interval}\". "
                             f"Valid options are: {valid_intervals}.")
        self.get_gradient_block().get_line(DakGradientKeys.interval_type).set(interval)

    def set_step_size_type(self, step_type: str) -> None:
        """
        Set how Dakota interprets the finite difference step size:
        "relative" (the default) scales it by the parameter value, "absolute"
        uses it directly, and "bounds" scales it by the parameter's bound range.
        "bounds" cannot be used with unbounded parameters; the study raises
        a ValueError when launched.

        :param step_type: one of "relative", "absolute" or "bounds".
        :type step_type: str
        :raises TypeError: if the step type is not a string.
        :raises ValueError: if the step type is not a valid option.
        """
        check_item_is_correct_type(step_type, str, "step_type")
        if step_type not in _STEP_SIZE_TYPES:
            raise ValueError(f"Invalid step size type \"{step_type}\". Valid options "
                             f"are: {', '.join(_STEP_SIZE_TYPES)}.")
        gradient_block = self.get_gradient_block()
        method_source_line = gradient_block.get_line(DakGradientKeys.method_source)
        method_source_line.set(step_type, index=_STEP_SIZE_TYPE_INDEX)

    def _get_step_size_type(self) -> str | None:
        method_source_line = self.get_gradient_block().get_line(
            DakGradientKeys.method_source)
        values = method_source_line.get_values()
        if len(values) <= _STEP_SIZE_TYPE_INDEX:
            return None
        return values[_STEP_SIZE_TYPE_INDEX]


class GradientCalibrationStudy(_GradientDakotaFile, DakotaCalibrationStudyBase):

    """
    The Gradient Calibration study is a local optimization study that uses
    finite difference gradients. It can quickly find a nearby minimum of a
    smooth objective from a good initial guess. It uses Dakota's NL2SOL least
    squares method by default; choose another method with
    :meth:`~matcal.dakota.local_calibration_studies.GradientCalibrationStudy.set_method`.

    The stopping settings have the same meaning for every method. ``f`` is
    MatCal's total objective (the sum of squared residuals for least squares
    methods, otherwise the sum of the objectives), parameters are scaled to
    their bounds, and an iterate is a point at which Dakota requests a
    gradient that improves the best ``f`` so far.

    * :meth:`set_convergence_tolerance`: relative drop in ``f`` between iterates.
    * :meth:`set_absolute_convergence_tolerance`: ``f`` at most the tolerance.
    * :meth:`set_variable_tolerance`: largest change of a scaled parameter
      between iterates.
    * :meth:`set_max_iterations` and :meth:`set_max_function_evaluations`.
    * :meth:`set_step_size`, :meth:`set_step_size_type` and
      :meth:`set_finite_difference_interval` for the finite
      difference gradients.

    Where a method has a Dakota keyword for a setting, MatCal passes the
    value to Dakota, which applies its own form of the test:

    =================  =====================  =================  ==================
    Method             relative               absolute           variable
    =================  =====================  =================  ==================
    nl2sol             convergence_tolerance  absolute_conv_tol  x_conv_tol
    rol                MatCal                 MatCal             variable_tolerance
    dot_*, conmin_mfd  MatCal                 MatCal             MatCal
    all other methods  convergence_tolerance  MatCal             MatCal
    =================  =====================  =================  ==================

    "MatCal" means MatCal checks the setting after each batch and stops
    Dakota when it is met; the results then report the best evaluation MatCal
    recorded. MatCal's relative test must hold for two consecutive iterates.
    DOT and CONMIN also stop on absolute objective change tests that Dakota
    does not expose, so MatCal gives them a Dakota tolerance of 1e-12 and
    checks the relative tolerance itself. The "optpp_*" methods also stop on
    a gradient norm test with a default tolerance of 1e-4, which ended most
    runs before the relative tolerance was met, so MatCal sets their
    ``gradient_tolerance`` to 1e-12. MatCal also counts function
    evaluations for rol, which has no Dakota limit for them. For rol MatCal
    writes ``matcal_rol_options.xml`` with an initial trust region radius of
    0.1 of each scaled parameter range and uses a variable tolerance of 1e-8
    unless one is set, because ROL's automatic initial radius and Dakota's
    default ROL step tolerance can stop it after one iteration on
    bound-scaled parameters. Dakota's own tests differ slightly from the
    definitions above: NL2SOL's relative test uses the predicted reduction,
    and NPSOL's convergence tolerance is an optimality tolerance.

    Parameters may be unbounded (a bound of -np.inf or np.inf, with a
    current value). Dakota does not scale them, so the variable tolerance
    and relative finite difference steps apply to their raw values, the
    "bounds" step size type is not allowed, and for rol MatCal leaves the
    initial trust region radius to ROL. "optpp_cg" requires every parameter
    to be unbounded.
    """

    _has_single_best_point = True

    def __init__(self, *parameters):
        DakotaCalibrationStudyBase.__init__(self, *parameters)
        _GradientDakotaFile.__init__(self, )

    def _prepare_dakota_input(self):
        self._check_step_size_type_suits_bounds()
        self._check_optpp_cg_parameters_are_unbounded()
        self._convergence_monitor = self._create_convergence_monitor()
        if self.get_method_type_block().name == _GradientMethodKeys.rol:
            _write_text_file(ROL_OPTIONS_FILENAME,
                             rol_options_xml(self._rol_initial_radius()))
        return super()._prepare_dakota_input()

    def _unbounded_parameter_names(self) -> list[str]:
        return [name for name, parameter in self._parameter_collection.items()
                if not parameter.is_bounded()]

    def _rol_initial_radius(self) -> float | None:
        # Dakota does not scale unbounded parameters, so a radius defined on
        # the scaled range has no meaning for them; ROL then picks its own.
        return None if self._unbounded_parameter_names() else ROL_INITIAL_RADIUS

    def _check_step_size_type_suits_bounds(self) -> None:
        unbounded = self._unbounded_parameter_names()
        if unbounded and self._get_step_size_type() == _BOUNDS_STEP_SIZE_TYPE:
            raise ValueError(
                "The \"bounds\" step size type scales steps by the bound range, "
                "which is infinite for the unbounded parameters "
                f"{', '.join(unbounded)}. Use \"relative\" or \"absolute\".")

    def _check_optpp_cg_parameters_are_unbounded(self) -> None:
        if self.get_method_type_block().name != _GradientMethodKeys.optpp_cg:
            return
        bounded = [name for name, parameter in self._parameter_collection.items()
                   if parameter.get_lower_bound() != -math.inf
                   or parameter.get_upper_bound() != math.inf]
        if bounded:
            raise ValueError(
                "\"optpp_cg\" does not support bounds. Give every parameter the "
                f"bounds -np.inf and np.inf; bounded parameters: {', '.join(bounded)}.")


class _NongradientMethodKeys():
    coliny_cobyla = "coliny_cobyla"
    coliny_pattern_search = "coliny_pattern_search"
    coliny_solis_wets = "coliny_solis_wets"
    mesh_adaptive_search = "mesh_adaptive_search"
    optpp_pds = "optpp_pds"


dakota_response_identifier.register(_NongradientMethodKeys.coliny_cobyla, 
                                    NongradientResponseBlock)
dakota_response_identifier.register(_NongradientMethodKeys.coliny_pattern_search, 
                                    NongradientResponseBlock)
dakota_response_identifier.register(_NongradientMethodKeys.coliny_solis_wets, 
                                    NongradientResponseBlock)
dakota_response_identifier.register(_NongradientMethodKeys.mesh_adaptive_search, 
                                    NongradientResponseBlock)
dakota_response_identifier.register(_NongradientMethodKeys.optpp_pds, 
                                    NongradientResponseBlock)


class _NongradientDakotaFile(DakotaCalibrationFile):
    _method_class = GeneralNongradientMethodType


class _NongradientDakotaFileWithVarTol(_NongradientDakotaFile):
    
    def set_variable_tolerance(self, value):
        """
        Set the variable convergence tolerance which limits the minimum step length for the algorithm and is a measure
        of algorithm convergence. A value greater than 0.0 and less than 1.0 is expected. For specifics,
        see the Dakota
        user manual.

        :param value: the desired variable tolerance
        :type value: float
        """
        check_value_is_real_between_values(value, 0, 1.0, "value")
        self.set_method_type_block_line(DakMethodKeys.variable_tolerance,
                                        value)

    def get_variable_tolerance(self):
        """
        Returns the variable tolerance size for the study.
        Returns None if it has not been specified.
        :rtype: float or None
        """
        method_type_block = self.get_method_type_block()
        value = None
        if DakMethodKeys.variable_tolerance in method_type_block.lines:
            value = method_type_block.get_line_value(DakMethodKeys.variable_tolerance)
        return value


class _MeshAdaptiveDakotaFile(_NongradientDakotaFileWithVarTol):

    valid_methods = [_NongradientMethodKeys.mesh_adaptive_search]
    
    class Keywords(_NongradientDakotaFileWithVarTol.Keywords):
        variable_neighborhood_search = "variable_neighborhood_search"

    def set_variable_neighborhood_search(self, value):
        """
        Set the variable neighborhood search parameter for the algorithm. It increases the number of objective
        function evaluations each iteration to search more of the space in an attempt to escape local minimums. For
        specifics, see the Dakota user manual. A value of 0 to 1.0 is expected.

        :param value: the desired variable tolerance
        :type value: float
        """
        check_value_is_real_between_values(value, 0, 1.0, "value")
        self.set_method_type_block_line(self.Keywords.variable_neighborhood_search, value)

    def get_variable_neighborhood_search(self):
        """
        Returns the variable neighborhood search for the study.
        Returns None if a value is not user specified
        
        :rtype: float or None
        """
        method_type_block = self.get_method_type_block()
        value = None
        if self.Keywords.variable_neighborhood_search in method_type_block.lines:
            value = method_type_block.get_line_value(self.Keywords.variable_neighborhood_search)
        return value


class _MeshAdaptiveSearchDefaults:
    method_specific_default_values = {}
    default_values = dict(**GeneralNongradientMethodType.default_values, 
                          **method_specific_default_values)


method_type_defaults_identifier.register(_NongradientMethodKeys.mesh_adaptive_search, 
                                         _MeshAdaptiveSearchDefaults.default_values)


class MeshAdaptiveSearchCalibrationStudy(_MeshAdaptiveDakotaFile, DakotaCalibrationStudyBase):
    """
    The Mesh Adaptive Search algorithm is a local optimization method that exhibits some robustness to noisy objective
    functions. The true global minimum may not be found, but this method can find a nearby minimum even if the
    objective function is not smooth. This method can require more iterations than a gradient based method
    but is cheaper than global search methods. It is useful if you are calibrating to a couple models with only a
    couple states and you know a decent initial guess for the parameters. This is the MatCal implementation of the
    mesh_adaptive_search method from Dakota.
    """

    def __init__(self, *parameters):
        DakotaCalibrationStudyBase.__init__(self, *parameters)
        _MeshAdaptiveDakotaFile.__init__(self, )
        self._set_method(_NongradientMethodKeys.mesh_adaptive_search)


class _ColinyNongradientDakotaFile(_NongradientDakotaFileWithVarTol):
    valid_methods = [_NongradientMethodKeys.coliny_cobyla, 
                     _NongradientMethodKeys.coliny_solis_wets, 
                     _NongradientMethodKeys.coliny_pattern_search]   

    def set_solution_target(self, value):
        """
        Specifies a target value for the objective function. Once the objective function goes below or reaches this
        value, the calibration will stop.

        :param value: solution target value
        :type value: float
        """
        check_item_is_correct_type(value, Real, "value")
        self.set_method_type_block_line(DakMethodKeys.solution_target, value)

    def get_solution_target(self):
        """
        Returns the solution target for the study. Returns 
        None if it has not been set.

        :rtype: float or None
        """
        method_type_block = self.get_method_type_block()
        value = None
        if DakMethodKeys.solution_target in method_type_block.lines:
            value = method_type_block.get_line_value(DakMethodKeys.solution_target)
        return value


class _ColinyCobylaDefaults:
    method_specific_default_values = {
                                      
                                      DakMethodKeys.convergence_tol:1e-3
                                      }
    default_values = dict(**GeneralNongradientMethodType.default_values, 
                          **method_specific_default_values)
    

method_type_defaults_identifier.register(_NongradientMethodKeys.coliny_cobyla, 
                                         _ColinyCobylaDefaults.default_values)


class CobylaCalibrationStudy(_ColinyNongradientDakotaFile, DakotaCalibrationStudyBase):
    """
    The Cobyla algorithm is a local optimization method that exhibits some robustness to noisy objective
    functions. The true global minimum may not be found, but this method can find a nearby minimum even if the
    objective function is not smooth. This method can require more iterations than a gradient based method
    but is cheaper than global search methods. It is useful if you are calibrating to a couple models with only a
    couple states and you know a decent initial guess for the parameters. This is the MatCal implementation of the
    coliny_cobyla method from Dakota.
    """
    def __init__(self, *parameters):
        DakotaCalibrationStudyBase.__init__(self, *parameters)
        _ColinyNongradientDakotaFile.__init__(self, )
        self._set_method(_NongradientMethodKeys.coliny_cobyla)


class _ColinySolisWetsDefaults:
    method_specific_default_values = {
                                      DakMethodKeys.convergence_tol:1e-3,
                                      }
    default_values = dict(**GeneralNongradientMethodType.default_values, 
                          **method_specific_default_values)
    
method_type_defaults_identifier.register(_NongradientMethodKeys.coliny_solis_wets,  
                                        _ColinySolisWetsDefaults.default_values)


class SolisWetsCalibrationStudy(_ColinyNongradientDakotaFile, DakotaCalibrationStudyBase):

    """
    The Solis Wets algorithm is a local optimization method that exhibits some robustness to noisy objective
    functions. The true global minimum may not be found, but this method can find a nearby minimum even if the
    objective function is not smooth. This method can require more iterations than a gradient based method
    but is cheaper than global search methods. It is useful if you are calibrating to a couple models with only a
    couple states and you know a decent initial guess for the parameters. This is the MatCal implementation of the
    coliny_solis_wets method from Dakota.
    """
    def __init__(self, *parameters):
        DakotaCalibrationStudyBase.__init__(self, *parameters)
        _ColinyNongradientDakotaFile.__init__(self, )
        self._set_method(_NongradientMethodKeys.coliny_solis_wets)

    
class _PatternSearchDakotaFile(_ColinyNongradientDakotaFile):

    valid_methods = [_NongradientMethodKeys.coliny_pattern_search]

    class Keywords(_ColinyNongradientDakotaFile.Keywords):
        exploratory_moves = "exploratory_moves"

    def set_exploratory_moves(self, value):
        """
        This can be used to set the way the pattern for the search is updated each iteration. Available options are
        "basic_pattern", "adaptive_pattern", and "multi_step". The default is currently "basic_pattern",
        which is subject to change. See Dakota manual for specifics.

        :param value: the exploratory move type to be used
        :type value: str
        """
        check_item_is_correct_type(value, str, "value")

        valid_types = ["basic_pattern", "adaptive_pattern", "multi_step"]
        if value not in valid_types:
            valid_types_string = '\n'.join(x for x in valid_types)
            raise ValueError("{} is not a valid \"exploratory moves\" option. The following are valid "
                                            "options: {}".format(value, valid_types_string))

        self.set_method_type_block_line(self.Keywords.exploratory_moves, value)

    def get_exploratory_moves(self):
        """
        Returns the exploratory moves pattern for the study.
        Returns None if it is not user specified.

        :rtype: str or None
        """
        method_type_block = self.get_method_type_block()
        value =None
        if self.Keywords.exploratory_moves in method_type_block.lines:
            value = method_type_block.get_line_value(self.Keywords.exploratory_moves)
        return value
    

class _ColinyPatternSearchDefaults:
    method_specific_default_values = { 
                                      DakMethodKeys.convergence_tol:1e-3}
    default_values = dict(**GeneralNongradientMethodType.default_values, 
                          **method_specific_default_values)


method_type_defaults_identifier.register(_NongradientMethodKeys.coliny_pattern_search, 
                                         _ColinyPatternSearchDefaults.default_values)


class PatternSearchCalibrationStudy(_PatternSearchDakotaFile, DakotaCalibrationStudyBase):
    """
    The Pattern Search algorithm is a local optimization method that exhibits some robustness to noisy objective
    functions. The true global minimum may not be found, but this method can find a nearby minimum even if the
    objective function is not smooth. This method can require more iterations than a gradient based method
    but is cheaper than global search methods. It is useful if you are calibrating to a couple models with only a
    couple states and you know a decent initial guess for the parameters. This is the MatCal implementation of the
    coliny_pattern_search method from Dakota.
    """

    def __init__(self, *parameters):
        DakotaCalibrationStudyBase.__init__(self, *parameters)
        _PatternSearchDakotaFile.__init__(self, )
        self._set_method(_NongradientMethodKeys.coliny_pattern_search)
    

class _OptppPdsDakotaFile(DakotaCalibrationFile):
    _method_class = GeneralNongradientMethodType
    valid_methods = [_NongradientMethodKeys.optpp_pds]

    class Keywords(DakotaCalibrationFile.Keywords):
        search_scheme_size = "search_scheme_size"

    def set_search_scheme_size(self, value):
        """
        Set the number of samples used for creating the simplex each iteration. Dakota has a default of 32
        and MatCal has a default of 10. This should be at least N+1 where N is the number of parameters being
        calibrated.

        :param value: the search scheme size
        :type value: int
        """
        check_value_is_positive_integer(value, "value")
        self.set_method_type_block_line(self.Keywords.search_scheme_size, value)

    def get_search_scheme_size(self):
        """
        Returns the search scheme for the study.

        :rtype: int
        """
        method_type_block = self.get_method_type_block()
        value = method_type_block.get_line_value(self.Keywords.search_scheme_size)
        return value


class _OptppPdsDefaults:
    class _Keywords:
        search_scheme_size = "search_scheme_size"

    method_specific_default_values = {_Keywords.search_scheme_size:10}
    default_values = dict(**GeneralNongradientMethodType.default_values, 
                          **method_specific_default_values)
    

method_type_defaults_identifier.register(_NongradientMethodKeys.optpp_pds, 
                                         _OptppPdsDefaults.default_values)


class ParallelDirectSearchCalibrationStudy(_OptppPdsDakotaFile, DakotaCalibrationStudyBase):

    """
    The Parallel Direct Search algorithm is a local optimization method that exhibits some robustness to noisy
    objective functions. The true global minimum may not be found, but this method can find a nearby minimum even if the
    objective function is not smooth. This method can require more iterations than a gradient based method
    but is cheaper than global search methods. It is useful if you are calibrating to a couple models with only a
    couple states and you know a decent initial guess for the parameters. This is the MatCal implementation of the
    optpp_pds method from Dakota. Note that although the algorithm is designed for parallel execution, Dakota has not
    yet implemented it as parallel so it runs in serial.
    """

    def __init__(self, *parameters):
        DakotaCalibrationStudyBase.__init__(self, *parameters)
        _OptppPdsDakotaFile.__init__(self, )
        self._set_method(_NongradientMethodKeys.optpp_pds)

