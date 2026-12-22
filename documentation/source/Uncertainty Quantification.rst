**************************
Uncertainty Quantification
**************************

A calibration finds the single parameter set that best fits the data.
Engineering predictions also need to know how far that answer can be
trusted, and how much the material itself varies. MatCal's uncertainty
quantification (UQ) tools estimate a probability distribution of the
calibrated parameters, so that the parameters can be sampled and pushed
forward through a model to put probabilities on its predictions.

The tools are designed around three goals:

#. **Low cost after an expensive calibration.** Material model calibrations
   often use finite element models that take minutes to hours per
   evaluation. Sampling methods such as Markov chain Monte Carlo need many
   thousands of evaluations and are rarely affordable for these models.
   MatCal's embedded Laplace study needs only :math:`2 n_\theta + 1`
   evaluations around the calibrated parameters, where :math:`n_\theta` is
   the number of parameters, and the classic Laplace study needs
   :math:`2 n_\theta^2 + 1`.
#. **Separating noise from material variability.** Experimental data
   usually show small, uncorrelated measurement noise and larger,
   correlated specimen-to-specimen variation. The embedded Laplace method
   attributes the correlated variation to a distribution of the parameters
   and the rest to noise. Its push-forward predictions then cover the
   variation seen in repeat experiments.
#. **Accurate posteriors when they are affordable.** For inexpensive models,
   or models replaced by surrogates, Bayesian calibration with MCMC samples
   the posterior directly. It captures non-Gaussian features that a Laplace
   approximation cannot.

MatCal provides the following tools:

* :class:`~matcal.core.parameter_studies.LaplaceStudy`: the embedded Laplace
  approximation. It estimates the distribution of the parameters across
  repeat experiments, as a mean and covariance, from repeat data and an
  optional noise level.
* :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy`: the classic
  Laplace approximation of the posterior of the best fit parameters. It is a
  Gaussian whose covariance comes from the objective Hessian.
* :class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`:
  variational inference. It fits a normal, uniform or beta distribution of
  the parameters, with full or diagonal dependence, to either the embedded
  error formulation of the Laplace study or the Bayesian posterior.
* :func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`:
  Bayesian calibration by MCMC through Dakota. It samples the posterior of
  the best fit parameters.
* :func:`~matcal.core.parameter_studies.sample_multivariate_normal`: draws
  parameter samples from a Laplace result. The samples can be evaluated with
  a :class:`~matcal.core.parameter_studies.ParameterStudy` to obtain
  push-forward predictions.

.. note::

   The methods answer two different questions. The classic Laplace and
   Bayesian methods ask *how uncertain are the best fit parameters?* That
   uncertainty shrinks as data are added. The embedded Laplace method asks
   *how much do the parameters vary from specimen to specimen?* That
   variation remains finite with more data. Choose the method that matches
   the question. To bound the variability of a population of parts, the
   embedded method is usually the appropriate one.

Laplace Approximation
=====================

Laplace Approximation Overview
------------------------------
The Laplace approximation replaces the parameter posterior with a Gaussian
centered at the calibrated parameters. In its classic form the covariance is
the inverse of the objective Hessian. MatCal's
:class:`~matcal.core.parameter_studies.LaplaceStudy` extends the method to
the embedded error formulation :cite:p:`jones2026laplace`. The data from
repeat experiments are explained by measurement noise plus a random
variation of the parameters. The parameter covariance is then found with
linear algebra from the sample covariance of the repeat residuals and the
model sensitivities, and it can be refined by an inexpensive optimization
that needs no further model evaluations. The method is exact for models that
are linear in their parameters and is an approximation otherwise.

Laplace Approximation Theory
----------------------------
.. include:: Laplace_Approximation_Theory.inc

Laplace Approximation Implementation
------------------------------------
.. include:: Laplace_Approximation_Implementation.inc

Variational Inference
=====================

Variational Inference Overview
------------------------------
The
:class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`
fits a distribution :math:`q_\phi(\theta)` from a chosen family to the
parameters by optimizing its variables :math:`\phi`. Like the
:class:`~matcal.core.parameter_studies.LaplaceStudy`, it starts from a
calibrated center and repeat data. Unlike the Laplace studies, the family
need not be Gaussian. Uniform and beta families stay within the parameter
bounds and can be skewed.

The study combines three choices:

* **Objective** (``set_objective``). ``"embedded_error"`` (the default)
  answers the embedded Laplace question, the variation of the parameters
  between repeats. ``"bayesian_posterior"`` answers the classic question,
  the uncertainty of the best fit parameters.
* **Forward model** (``set_forward_model``). ``"linear"`` (the default)
  and ``"quadratic"`` expand the residuals about the center using the
  gradient or Hessian finite-difference stencil, so they need only
  :math:`2 n_\theta + 1` or :math:`2 n_\theta^2 + 1` evaluations.
  ``"direct"`` evaluates the model at every sample during the fit, which
  is only affordable for inexpensive models and surrogates.
* **Family** (``set_variational_family``). ``"normal"``, ``"uniform"`` or
  ``"beta"``, each with ``"full"`` or ``"diagonal"`` dependence. For the
  uniform and beta families, full dependence joins the marginals with a
  Gaussian copula.

Variational Inference Theory
----------------------------
Write the repeat residuals at the center as
:math:`\mathbf{r}_k = \mathbf{m}(\theta_c) - \mathbf{y}_k` and the change of
the model from the center as
:math:`\mathbf{d}(\theta) = \mathbf{m}(\theta) - \mathbf{m}(\theta_c)`.

For the embedded error objective each repeat comes from its own parameter
draw, :math:`\mathbf{y}_k = \mathbf{m}(\theta_k) + \eta` with
:math:`\theta_k \sim q_\phi` and :math:`\eta \sim N(0, \sigma^2 I)`. The
push forward of :math:`q_\phi` is approximated by a normal distribution
with the mean :math:`\mu_d` and covariance :math:`\Sigma_d` of
:math:`\mathbf{d}(\theta)` under :math:`q_\phi`, and the study maximizes
the average log likelihood of the repeats

.. math::

   L(\phi) = \frac{1}{n_r} \sum_{k=1}^{n_r}
   \log N\left(-\mathbf{r}_k ;\, \mu_d,\, \Sigma_d + \sigma^2 I\right).

For a linear model and a normal family centered at :math:`\theta_c` this is
the objective of the fitted covariance of the
:class:`~matcal.core.parameter_studies.LaplaceStudy`.

For the Bayesian posterior objective all repeats share one parameter value
and the study maximizes the evidence lower bound

.. math::

   \mathrm{ELBO}(\phi) = E_{q_\phi}\left[\sum_{k=1}^{n_r}
   \log N\left(\mathbf{r}_k + \mathbf{d}(\theta);\, 0,\, \sigma^2 I\right)
   + \log p(\theta)\right] + H[q_\phi],

where :math:`H` is the entropy of the family. The prior :math:`p` is flat
unless one is given with ``set_log_prior``. For the uniform and beta
families a flat prior equals a uniform prior on the parameter bounds.

Variational Inference Implementation
------------------------------------
The expectations are averages over a fixed set of standard normal draws
(``set_number_of_samples``, default 200, and ``set_seed``). Samples are
transformed draws: :math:`\theta = \mu + L z` for the normal family, and
quantile functions of the (copula correlated) normal probabilities for the
uniform and beta families. With the draws fixed, the objective is a smooth
deterministic function of :math:`\phi`, which is maximized with L-BFGS-B
for the linear and quadratic forward models and with Nelder-Mead for the
direct forward model. Every Nelder-Mead objective evaluation runs one
batch of model evaluations, so limit it with ``set_maximum_iterations``.
Samples outside the parameter bounds are evaluated at the nearest bound.

The objectives need a positive noise level, from ``set_noise_estimate`` or
``set_estimate_noise``. As in the embedded Laplace study, residuals are in
raw data units under one noise level. The results include the fitted family
variables (for example ``normal_covariance``, ``uniform_lower_bounds`` or
``beta_alpha`` and ``copula_correlation``) and the ``mean`` and
``covariance`` of the family estimated from the draws. Draw samples for
push-forward studies with
:meth:`~matcal.core.variational_inference_study.VariationalInferenceStudy.sample_surrogate_posterior`.

Bayesian Calibration
====================

Bayesian Calibration Overview
-----------------------------
Bayesian calibration samples the posterior distribution of the parameters
with Markov chain Monte Carlo. MatCal uses Dakota's delayed rejection
adaptive Metropolis (DRAM) samplers from the QUESO and MUQ libraries. The
samples represent the posterior without assuming it is Gaussian. They
capture skewness, curvature, correlations and the truncation by the
parameter bounds. Each chain sample costs at least one model evaluation,
and more with delayed rejection, so these studies are best suited to
inexpensive models and surrogates. A Laplace
study at the calibrated parameters provides a good starting proposal
covariance.

Bayesian Calibration Theory
---------------------------
.. include:: Bayesian_Calibration_Theory.inc

Bayesian Calibration Implementation
-----------------------------------
.. include:: Bayesian_Calibration_Implementation.inc

Uncertainty Quantification Verification
=======================================
The verification examples compare each tool with a known answer. The
Bayesian comparisons use a reference posterior computed by evaluating the
likelihood on a fine grid that contains essentially all of the posterior
probability. The comparisons use
three metrics:

* the relative error in the posterior mean;
* the relative Frobenius norm error in the posterior covariance;
* the Wasserstein-1 distance :math:`W_1` between each marginal distribution
  and the reference marginal, divided by the reference standard deviation.

:math:`W_1` is the area between the two cumulative distribution functions.
It is sensitive to differences in shape, such as skewness, that the first
two moments miss.

.. include:: uq_verification_examples/index.rst
   :start-after: :orphan:

UQ Verification Results
-----------------------
The DRAM chains in these examples had 20,000 samples, of which the first
2,000 were discarded as burn-in. They started at the least squares solution
with a Laplace proposal covariance. The two posterior examples end with a
table of the number of samples, model evaluations and effective sample
sizes of their chains.

**Gaussian posterior.** For the linear model of
:ref:`uq_verification_examples/plot_a_linear_gaussian_posterior_verification:Gaussian Posterior Verification: Linear Model`, the classic Laplace
covariance rescaled to the known noise level equals the analytic posterior
covariance. Both match the grid reference to within the sampling error of
the comparison. The covariance returned by the classic Laplace study is
about half the analytic covariance for this data set. This is because the
study estimates the noise from the residuals of a single realization of
only 20 noisy points. The DRAM chains match the reference to within the
Monte Carlo error expected from their effective sample sizes.

**Embedded parameter scatter.** For the repeat data of
:ref:`uq_verification_examples/plot_b_embedded_laplace_normal_scatter_verification:Embedded Laplace Verification: Multivariate Normal Parameter Scatter`,
the noise estimate recovers :math:`\sigma = 0.01` to within 1 %. The linear
algebra covariance estimate matches the sample covariance of the 32
parameter draws to within 0.3 %, with the noise both known and estimated.
The fitted covariance is 3 % smaller, which matches the
:math:`(n_r - 1)/n_r` factor between the population and sample covariance
estimators described in the implementation details.

**Non-Gaussian posterior.** For the saturating model of
:ref:`uq_verification_examples/plot_c_nonlinear_non_gaussian_posterior_verification:Non-Gaussian Posterior Verification: Saturating Model`, the Laplace
approximation errs by 13 % in the posterior mean and 70 % in the
covariance. The posterior standard deviation of :math:`a` is 0.94, about
twice the Laplace estimate, because of the long tail toward large
:math:`a`. DRAM reduces the mean error by a factor of three to six and the
marginal :math:`W_1` distances by a factor of two to five. With effective
sample sizes near 300, the chains are not long enough to resolve the tail
toward the bound at :math:`a = 10`, so they underestimate the standard
deviation of :math:`a`. For heavy tailed posteriors like this one, use
chains with effective sample sizes of several thousand.

**Variational families.** For the quadratic model of
:ref:`uq_verification_examples/plot_d_variational_inference_family_verification:Variational Inference Verification: Family Comparison`,
whose posterior is strongly correlated, skewed and truncated by a bound,
the quadratic forward model is exact, so the differences come from the
families alone. The diagonal families cannot represent the correlation of
about -0.95 and underestimate the variances by more than a factor of ten.
With full dependence the uniform and beta families reduce the mean error of
the Laplace approximation from 12 % to 2-3 % and the marginal :math:`W_1`
distances by a factor of two to four, and they place no probability outside
the bounds, where the Laplace approximation places 18 %. All variational
fits underestimate the spread of the tail, as expected for the reverse
Kullback-Leibler divergence that the evidence lower bound minimizes, so
their covariance errors (33 % to 43 %) are larger than that of the Laplace
approximation (15 %).

QUESO is the current default DRAM library, based on these verification
tests.

Method Comparison and User Guide
================================
The verification examples lead to the following guidelines.

Use the embedded :class:`~matcal.core.parameter_studies.LaplaceStudy` when:

#. the goal is the spread of material behavior across specimens, for
   example to propagate material variability into a structural prediction;
#. repeat experiments are available. More repeats than parameters are
   needed for the default covariance estimator;
#. the model is expensive, so only a few evaluations beyond the calibration
   are affordable.

Use :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` when the
goal is the uncertainty of the best fit parameters, the model is expensive,
and the posterior is expected to be close to Gaussian. This holds when the
data constrain all parameters well and the model is not strongly nonlinear
over the posterior.

Use :class:`~matcal.core.variational_inference_study.VariationalInferenceStudy`
when a Gaussian is not adequate, for example when samples must stay within
the parameter bounds or the distribution is skewed, but MCMC is too
expensive. With the linear or quadratic forward model it costs the same
evaluations as a Laplace study. Use full dependence unless the parameters are known
to be nearly independent.

Use :func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`
when the goal is the uncertainty of the best fit parameters and the model or
its surrogate can be evaluated tens of thousands of times. It is the right
choice when the posterior may be skewed or curved, such as with sparse data,
nearly unidentifiable parameter combinations or parameters near their
bounds.

Issues to be aware of:

#. The Laplace approximations are Gaussians. Samples from them are not
   limited to the parameter bounds or to physically admissible values, and
   they cannot represent skewed or curved posteriors, as seen in
   :ref:`uq_verification_examples/plot_c_nonlinear_non_gaussian_posterior_verification:Non-Gaussian Posterior Verification: Saturating Model`.
#. Both Laplace studies assume the center is the objective minimum.
   Calibrate to convergence first, and check that the finite-difference
   stencil fits inside the parameter bounds.
#. The embedded study uses raw residuals in data units with one noise
   level for all fields. Provide the noise level from knowledge of the
   measurement system, or estimate it with
   :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`.
#. The Bayesian studies are only as correct as their likelihood. Weight
   every objective by the noise in its data, for example with
   :class:`~matcal.core.residuals.NoiseWeightingConstant`, and do not
   condition the data, as described in the Bayesian calibration
   implementation section.
#. MCMC chains must be long enough to converge. Check trace plots, compare
   chains with different seeds or the two halves of one chain, and start
   from a calibrated point with a Laplace proposal covariance. Remember that
   the number of samples includes the burn-in.
#. Variational fits tend to underestimate the spread of the distribution,
   especially in its tails, and diagonal families underestimate it badly
   when the parameters are correlated, as seen in
   :ref:`uq_verification_examples/plot_d_variational_inference_family_verification:Variational Inference Verification: Family Comparison`.
#. The direct forward model of the variational inference study runs one
   batch of ``number_of_samples`` model evaluations per objective
   evaluation. Each evaluation goes through the full MatCal evaluation
   pipeline, so even a Python model costs seconds per batch, and a fit can
   take an hour or more. Prefer the quadratic forward model where it is adequate.

Uncertainty Quantification Validation and Template Examples
===========================================================
The following examples show complete uncertainty quantification workflows
that are intended to be copied and modified for new studies. Each is a
single self-contained file. It calibrates a model to one set of data,
quantifies the parameter uncertainty, and then validates the prediction
against data that were not used in the calibration. Replace the synthetic
data generation with your data import and the Python model with your
model.

.. include:: uq_validation_examples/index.rst
   :start-after: :orphan:
