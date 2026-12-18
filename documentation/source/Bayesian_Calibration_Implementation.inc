MatCal runs Bayesian calibrations through Dakota's ``bayes_calibration``
method :cite:p:`dakota`. Create the study with the
:func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`
function. Its ``library`` argument selects the DRAM implementation:
``"queso"`` (the default) uses QUESO
:cite:p:`prudencio2012queso`, and ``"muq"`` uses MUQ.

A typical study is set up as follows:

.. code-block:: python

   parameters = ParameterCollection(
       "bayes",
       Parameter("Y", 100, 300, calibrated["Y"], distribution="uniform_uncertain"),
       Parameter("A", 500, 2500, calibrated["A"], distribution="uniform_uncertain"))

   objective = CurveBasedInterpolatedObjective("strain", "stress")
   objective.set_field_weights(NoiseWeightingConstant(stress=noise))

   study = DramBayesianCalibrationStudy(parameters)
   study.add_evaluation_set(model, objective, data)
   study.set_proposal_covariance(1.0, 100.0)  # or a Dakota string, see below
   study.set_number_of_samples(22000)
   study.set_number_of_burnin_samples(2000)
   study.set_random_seed(1234)
   study.set_results_storage_options(minimal=True)
   results = study.launch()

Prior
^^^^^
Each parameter is written to Dakota as a ``uniform_uncertain`` variable
between its bounds, with its current value as the starting point of the
chain. Give the parameters ``distribution="uniform_uncertain"``. Use bounds
that contain the whole posterior, because the bounds truncate it. Other
prior distributions are not available.

Likelihood
^^^^^^^^^^
Dakota evaluates the likelihood of Eq. :eq:`eq_bayes_log_likelihood` with
the residuals that MatCal sends, assuming unit variance. For a Bayesian
study, MatCal sends each objective's residuals after its field weights are
applied, but before the normalization of the objective's metric function
(see :ref:`MatCal Features and Objects:MatCal Objective Calculations`). By default it also does not
condition the data. A residual weighted by its noise level is therefore
:math:`(m_i - y_i)/\sigma_i`, so weight every objective by the noise in its
data:

* use :class:`~matcal.core.residuals.NoiseWeightingConstant` when a field
  has one noise level, for example from the measurement system or the
  high-frequency scatter of the data, or
* use :class:`~matcal.core.residuals.NoiseWeightingFromFile` when the data
  include a ``<field>_noise`` column with a noise level for each point.

The study logs a warning for objectives without noise weighting, whose
residuals would be treated as having unit noise in data units. It also
warns when a data conditioner other than
:class:`~matcal.core.data.ReturnPassedDataConditioner` is passed to
``add_evaluation_set``, because conditioning rescales the likelihood.

Each weighted residual counts as an independent observation. If several
points repeat the same observation, for example a constant signal sampled
at many times, the noise weight must account for their correlation.
Repeat data sets each contribute their own residuals and therefore narrow
the posterior, as expected for independent repeats.

The total objective reported in the study results still uses the metric
normalization, so it is not the misfit seen by Dakota.

Study options
^^^^^^^^^^^^^
``set_number_of_samples``
    The total number of chain samples (Dakota ``chain_samples``),
    *including* the burn-in samples. The default is 100, which is only
    useful for testing. The exported chain has
    ``number_of_samples - number_of_burnin_samples`` samples.

``set_number_of_burnin_samples``
    The number of initial samples that Dakota discards
    (``burn_in_samples``). The default is 10, and the value must be a
    positive integer. MatCal does not trim or thin the exported chain
    further.

``set_proposal_covariance``
    The initial proposal covariance. One value applies to all parameters,
    and one value per parameter sets a diagonal covariance. A string is
    passed to Dakota unchanged, so a full matrix can be given as
    ``"values c11 c12 c21 c22 matrix"``, for example from a Laplace study.
    Both libraries require a proposal covariance.

``set_random_seed``
    The seed of the chain, for reproducible results.

``set_results_storage_options``
    The posterior comes from the chain file, not from MatCal's evaluation
    history. ``minimal=True`` keeps the in-progress results file small,
    which matters for chains of many thousands of evaluations.

Each chain sample needs one or more model evaluations, depending on the
delayed rejection stages. The verification examples report the number of
model evaluations and the effective sample size of each chain.

Results
^^^^^^^
Dakota writes the chain to ``dakota_mcmc_tabular.csv``. MatCal reads it,
saves the parameter samples to ``matcal_mcmc_chain.joblib`` and computes the
results from the exported chain:

* ``MAP``: the maximum a posteriori point reported by Dakota;
* ``mean`` and ``stddev``: the chain mean and standard deviation of each
  parameter;
* ``pearson``: the chain correlation matrix;
* ``covariance``: the chain covariance matrix, which is also written to
  ``covariance.csv``. Its diagonal equals ``stddev`` squared.

For example, use ``results.mean.Y`` and
``results.outcome["covariance:Y:A"]``. The saved chain can be loaded with
:func:`~matcal.core.serializer_wrapper.matcal_load` for further processing,
such as push-forward sampling, trace plots or pair plots. See
:ref:`uq_validation_examples/plot_b_bayesian_calibration_validation_template:Bayesian Calibration Template: Saturating Hardening Model`.

Default library
^^^^^^^^^^^^^^^
QUESO is the current default DRAM library, based on the verification testing
in :ref:`Uncertainty Quantification:UQ Verification Results`.
