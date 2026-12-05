"""
This module contains MatCal's interface to Dakota's uncertainty quantification methods.
"""
from collections.abc import Mapping
from numbers import Real

import numpy as np

from matcal.core.data import (
    DataConditionerBase,
    ReturnPassedDataConditioner,
)
from matcal.core.logger import initialize_matcal_logger
from matcal.core.object_factory import BasicIdentifier
from matcal.core.residuals import NoiseWeightingConstant, NoiseWeightingFromFile
from matcal.core.utilities import (check_value_is_positive_integer, 
                                   check_value_is_nonnegative_real)       

from matcal.dakota.dakota_constants import DAKOTA_MCMC_CHAIN_FILE
from matcal.dakota.dakota_studies import DakotaStudyBase
from matcal.dakota.input_file_writer import (DakotaFileWithSeed, BaseMethodType,
                                             check_number_of_samples, 
                                             dakota_response_identifier, 
                                             NongradientResidualsResponseBlock, 
                                             NongradientResponseBlock)


logger = initialize_matcal_logger(__name__)

non_garident_bayes_type = "bayes_calibration"


class _AdaptiveMetropolisMethod(BaseMethodType):
    type = non_garident_bayes_type

    class Keywords():
        adaptive_metroplis = "adaptive_metropolis"
        proposal_covariance = "proposal_covariance"
        burn_in_samples = "burn_in_samples"
        export_chain_points_file = "export_chain_points_file"
        chain_samples = "chain_samples"
        queso = "queso"

    required_keys = [Keywords.chain_samples, Keywords.proposal_covariance]

    default_values = {Keywords.queso:True,
                      Keywords.chain_samples:100, 
                      Keywords.burn_in_samples:10,
                      Keywords.adaptive_metroplis:True,
                      Keywords.export_chain_points_file:f'"{DAKOTA_MCMC_CHAIN_FILE}"'
                      }


class _DramMethodQueso(BaseMethodType):
    type = non_garident_bayes_type

    class Keywords():
        dram = "dram"
        proposal_covariance = "proposal_covariance"
        burn_in_samples = "burn_in_samples"
        export_chain_points_file = "export_chain_points_file"
        chain_samples = "chain_samples"
        queso = "queso"

    required_keys = [Keywords.chain_samples, Keywords.proposal_covariance]

    default_values = {Keywords.queso:True,
                      Keywords.chain_samples:100, 
                      Keywords.burn_in_samples:10,
                      Keywords.dram:True,
                      Keywords.export_chain_points_file:f'"{DAKOTA_MCMC_CHAIN_FILE}"'
                      }


class _DramMethodMuq(BaseMethodType):
    type = non_garident_bayes_type

    class Keywords():
        dram = "dram"
        proposal_covariance = "proposal_covariance"
        burn_in_samples = "burn_in_samples"
        export_chain_points_file = "export_chain_points_file"
        chain_samples = "chain_samples"
        muq = "muq"

    required_keys = [Keywords.chain_samples, Keywords.proposal_covariance]

    default_values = {Keywords.muq:True,
                      Keywords.chain_samples:100, 
                      Keywords.burn_in_samples:10,
                      Keywords.export_chain_points_file:f'"{DAKOTA_MCMC_CHAIN_FILE}"',
                      Keywords.dram:True
                      }


dakota_response_identifier.register(non_garident_bayes_type, 
                                    NongradientResidualsResponseBlock)


class DakotaBayesFileBase(DakotaFileWithSeed):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._set_method(self._method_class.type)
    
    def set_number_of_samples(self, number_of_samples):
        """
        Set the number of samples.

        :param number_of_samples: number of samples desired for the study
        :type number_of_samples: int
        """
        check_number_of_samples(number_of_samples)
        self.set_method_type_block_line(self._method_class.Keywords.chain_samples,
                                         number_of_samples)

    def get_number_of_samples(self):
        """
        Returns the number of samples for the study.

        :rtype: int
        """
        method_type_block = self.get_method_type_block()
        value = method_type_block.get_line_value(self._method_class.Keywords.chain_samples)
        return value

    def set_number_of_burnin_samples(self, value):
        """
        Set the total number of burn-in samples for the study.

        :param value: number of burn-in samples to run
        :type value: int
        """
        check_value_is_positive_integer(value, "value")
        self.set_method_type_block_line(self._method_class.Keywords.burn_in_samples, value)

    def get_number_of_burnin_samples(self):
        """
        Returns the number of burn-in samples for the study.

        :rtype: int
        """
        method_type_block = self.get_method_type_block()
        value = method_type_block.get_line_value(self._method_class.Keywords.burn_in_samples)
        return value

    def set_proposal_covariance(self, *proposal_covariance):
        """
        Set the proposal covariance for the parameters.
        This can be set as the same value for all parameters
        or as a specific value for each parameter. It can
        also
        accept any custom string 
        format that a Dakota input deck can accept.

        :param proposal_covariance: the proposal covariance value/values:
            a single float; a comma separated list or 
            unpacked list of floats of length N, 
            where N is the number of study parameters; 
            a custom string valid for covariance specification 
            in a Dakota input deck.
        :type proposal_covariance: str or float
        """
        if len(proposal_covariance) == 1:
            proposal_covariance = proposal_covariance[0]
            if isinstance(proposal_covariance, str):  # custom format compatible with dakotas
                proposal_covariance = proposal_covariance
            elif isinstance(proposal_covariance, Real):
                check_value_is_nonnegative_real(proposal_covariance, "proposal_covariance")
                proposal_covariance = self._get_uniform_diagonals(proposal_covariance)
        else:
            proposal_covariance = self._get_general_diagonals(proposal_covariance)
        self.set_method_type_block_line(self._method_class.Keywords.proposal_covariance, 
                                        proposal_covariance)

    def _get_general_diagonals(self, proposal_covariances):
        for proposal_covariance in proposal_covariances:
            check_value_is_nonnegative_real(proposal_covariance, "proposal_covariance")
        return "diagonal values " + " ".join(map(str, proposal_covariances))

    def _get_uniform_diagonals(self, proposal_covariance):
        return "diagonal values " + str(proposal_covariance)

    def get_proposal_covariance(self):
        """
        Returns the processed proposal covariance for the study.
        Returns None if not user specified.
        :rtype: str or None
        """
        method_type_block = self.get_method_type_block()
        value = None
        if self._method_class.Keywords.proposal_covariance in method_type_block.lines:
            proposal_covar_kw = self._method_class.Keywords.proposal_covariance
            value = method_type_block.get_line_value(proposal_covar_kw)
        return value


class _DakotaQuesoFileAM(DakotaBayesFileBase):
    _method_class = _AdaptiveMetropolisMethod
    valid_methods = [_AdaptiveMetropolisMethod.type]


class _DakotaMuqFileDram(DakotaBayesFileBase):
    _method_class = _DramMethodMuq
    valid_methods = [_DramMethodMuq.type]


class _DakotaQuesoFileDram(DakotaBayesFileBase):
    _method_class = _DramMethodQueso
    valid_methods = [_DramMethodQueso.type]


class _BayesianCalibrationStudyBase(DakotaStudyBase):
    """
    Not intended for users: shared behavior of the Dakota Bayesian
    calibration studies.

    Dakota evaluates the Gaussian log likelihood ``-0.5 * sum(r**2)`` of the
    residuals it receives, assuming unit variance. These studies therefore
    send the noise-weighted residuals before MatCal's metric normalization,
    and default to no data conditioning, so that a residual weighted by its
    noise level is ``(m - y) / sigma``.
    """
    study_class = "Bayes"

    def add_evaluation_set(self, model, objectives, data=None, states=None,
                           data_conditioner_class=ReturnPassedDataConditioner):
        """
        See :meth:`~matcal.core.study_base.StudyBase.add_evaluation_set`.
        Bayesian studies default to
        :class:`~matcal.core.data.ReturnPassedDataConditioner` because data
        conditioning rescales the residuals and therefore the likelihood.
        Weight each objective by the noise in its data, for example with
        :class:`~matcal.core.residuals.NoiseWeightingConstant`, so that the
        residuals have unit variance.
        """
        super().add_evaluation_set(model, objectives, data, states,
                                   data_conditioner_class)
        _warn_if_conditioned(data_conditioner_class)
        for objective in self._iterate_objectives():
            _warn_if_not_noise_weighted(objective)

    def _iterate_objectives(self):
        for evaluation_set in self._evaluation_sets.values():
            for objective_set in evaluation_set.objective_sets:
                yield from objective_set.objectives.values()

    def _format_parameter_batch_eval_results(self, batch_raw_objectives,
                                             flattened_batch_results,
                                             total_objs, parameter_sets, batch_qois):
        combined_objectives, _, evaluation_names = flattened_batch_results
        likelihood_residuals = _get_likelihood_residuals(batch_raw_objectives)
        return super()._format_parameter_batch_eval_results(
            batch_raw_objectives,
            (combined_objectives, likelihood_residuals, evaluation_names),
            total_objs, parameter_sets, batch_qois)

    def _study_specific_postprocessing(self):
        """"""

    def _package_results(self, dakota_results):
        return dakota_results

    def _return_output_information(self, output_filename):
        return self._dakota_reader(output_filename).parse_bayes()


def _get_likelihood_residuals(batch_raw_objectives: Mapping) -> list:
    """Return the noise-weighted, unnormalized residuals of each evaluation.

    :param batch_raw_objectives: objective results keyed by evaluation, then
        by model and objective name.
    :return: one residual array per evaluation, in evaluation order.
    """
    residuals = []
    for evaluation_results in batch_raw_objectives.values():
        evaluation_residuals = [
            np.asarray(result.get_flattened_weighted_conditioned_residuals())
            for model_results in evaluation_results.values()
            for result in model_results.values()]
        residuals.append(np.concatenate(evaluation_residuals))
    return residuals


def _warn_if_conditioned(data_conditioner_class: type[DataConditionerBase]) -> None:
    """Warn if a data conditioner will rescale the Bayesian likelihood."""
    if data_conditioner_class is not ReturnPassedDataConditioner:
        logger.warning(
            f"The data conditioner {data_conditioner_class.__name__} rescales the "
            "residuals of a Bayesian calibration and therefore its likelihood. Use "
            "ReturnPassedDataConditioner unless the conditioned residuals have unit "
            "noise variance.")


def _warn_if_not_noise_weighted(objective) -> None:
    """Warn if an objective's residuals are not divided by the data noise."""
    noise_weightings = (NoiseWeightingConstant, NoiseWeightingFromFile)
    if not any(isinstance(weight, noise_weightings)
               for weight in objective.field_weights):
        logger.warning(
            f"Objective \"{objective.name}\" has no noise weighting. Its residuals "
            "are treated as having unit noise variance in the Bayesian likelihood. "
            "Weight the objective by the data noise, for example with "
            "NoiseWeightingConstant.")


class AdaptiveMetropolisBayesianCalibrationStudy(_DakotaQuesoFileAM,
                                                 _BayesianCalibrationStudyBase):
    """
    Runs a Bayesian calibration study for a given parameter 
    collection and set of evaluation sets. The current 
    values for the parameters sent to this study should be 
    from a traditional calibration method that located an 
    objective minimum.
    """

    def __init__(self, *parameters):
        DakotaStudyBase.__init__(self, *parameters)
        _DakotaQuesoFileAM.__init__(self, )


class QuesoDramBayesianCalibrationStudy(_DakotaQuesoFileDram,
                                        _BayesianCalibrationStudyBase):

    def __init__(self, *parameters):
        DakotaStudyBase.__init__(self, *parameters)
        _DakotaQuesoFileDram.__init__(self, )


class MuqDramBayesianCalibrationStudy(_DakotaMuqFileDram,
                                      _BayesianCalibrationStudyBase):

    def __init__(self, *parameters):
        DakotaStudyBase.__init__(self, *parameters)
        _DakotaMuqFileDram.__init__(self, )


matcal_dram_selector = BasicIdentifier()
matcal_dram_selector.register('queso', QuesoDramBayesianCalibrationStudy)
matcal_dram_selector.register('muq', MuqDramBayesianCalibrationStudy)
    
    
def DramBayesianCalibrationStudy(*parameters, library='queso'):
    """
    Runs a Bayesian calibration study for a given parameter 
    collection and set of evaluation sets. The current 
    values for the parameters sent to this study should be 
    from a traditional calibration method that located an 
    objective minimum.
    
    DRAM stands for Delayed Rejection Adaptive Metropolis. Delayed Rejection
    means that there is some memory in the method that the sampling of points 
    which may improve the efficiency of the chain. The adaptive part of the 
    name means the calibration will perform adaptive adjustments 
    to their proposal covariance. This puts less weight on the initial
    guess used to define the proposal covariance. But the better the user submitted
    values, the more efficient the early chain will be. 
    
    The likelihood is Gaussian with unit variance in the residuals that
    MatCal sends to Dakota. These are the noise-weighted residuals before
    MatCal's metric normalization, and by default the data are not
    conditioned. Weight each objective by the noise in its data, for example
    with :class:`~matcal.core.residuals.NoiseWeightingConstant`, so that each
    residual is the model minus the data divided by its noise standard
    deviation. The study warns about objectives without noise weighting.

    The returned study is configured with ``set_number_of_samples`` (the
    chain length, including burn-in), ``set_number_of_burnin_samples``,
    ``set_proposal_covariance`` and ``set_random_seed``.

    There are two library options for using DRAM, QUESO and MUQ. Both
    export the posterior chain to a file that MatCal reads to compute
    the posterior statistics returned in the study results. Both require
    a proposal covariance to be set with
    ``set_proposal_covariance`` before the study is launched.
    
    :param parameters: The parameters of interest for the study.
    :type parameters: list(:class:`~matcal.core.parameters.Parameter`) or
        :class:`~matcal.core.parameters.ParameterCollection`
    
    :param library: Which library to use for the back end Bayesian calculations. 
        The options are "queso" (the default) and "muq".
    """
    return matcal_dram_selector.identify(library)(*parameters)