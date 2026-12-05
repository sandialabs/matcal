r"""
Gaussian Posterior Verification: Linear Model
=============================================

This example verifies MatCal's uncertainty quantification tools on a problem
where the posterior is exactly a multivariate normal distribution. It is
part of the verification example set for uncertainty quantification. These
examples demonstrate the behavior of the tools; they are not meant to be used
as templates for user MatCal files.

The model is linear in its two parameters,

.. math::

   y = a x + b ,

and the synthetic data are the model at :math:`a=2`, :math:`b=1` plus
independent Gaussian noise with standard deviation :math:`\sigma = 0.05` at
20 points on :math:`x \in [0, 1]`. With a flat prior on the parameter bounds,
which are wide enough that the truncation is negligible, the posterior is

.. math::

   p(\boldsymbol{\theta} | \mathsf{D}) = \mathcal{N}\left(\boldsymbol{\theta}^*,
   \sigma^2 \left(\mathsf{X}^T \mathsf{X}\right)^{-1}\right)

where :math:`\mathsf{X} = [\mathbf{x}, \mathbf{1}]` and
:math:`\boldsymbol{\theta}^*` is the least squares solution. The Laplace
approximation is exact for this problem, so the classic Laplace Hessian,
the DRAM Bayesian calibrations and a brute-force grid evaluation of the
posterior should agree. The classic Laplace study scales its covariance by
its own noise estimate rather than the known noise level, and each DRAM
chain carries a Monte Carlo error set by its effective sample size, so the
comparison accounts for both.

The example compares:

#. the analytic posterior,
#. :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` at the least
   squares solution,
#. :func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`
   with the QUESO and MUQ libraries, and
#. a reference posterior evaluated on a 600 by 600 grid spanning
   :math:`\pm 10` standard deviations of the analytic posterior.
"""

# sphinx_gallery_thumbnail_number = 1

###############################################################################
# Linear problem setup
# --------------------
# The shared helpers define the model, the synthetic data and an objective
# weighted by the noise level, so that its weighted residuals are
# :math:`(m - y)/\sigma`. These are the residuals a Bayesian calibration
# study sends to Dakota. Before running any study we confirm their values so
# that the likelihood Dakota uses matches the grid reference.

from includes.uq_verification_common import (
    LINEAR_PROBLEM,
    analytic_linear_posterior,
    calibrate,
    check_residuals_are_noise_normalized,
    compute_grid_posterior,
    limits_around,
    make_noisy_data,
    rescale_to_known_noise,
    run_available_dram_studies,
    run_classic_laplace,
)
from includes.uq_verification_plots import (
    compare_methods,
    plot_joint_posterior,
    plot_marginals,
    print_sampling_table,
    print_table,
)

problem = LINEAR_PROBLEM
data = make_noisy_data(problem)
check_residuals_are_noise_normalized(problem, data, problem.true_parameters)

###############################################################################
# Linear model calibration and Laplace approximation
# --------------------------------------------------
# A least squares calibration finds :math:`\boldsymbol{\theta}^*`. The classic
# Laplace study then evaluates the finite-difference Hessian there.
#
# The classic study does not take a noise level as input. It estimates
# :math:`\hat{\sigma}^2` as the variance of the residuals at the center,
# so its covariance is scaled by :math:`(\hat{\sigma}/\sigma)^2` relative to
# the analytic result. With only 20 data points the residual variance of a
# single noise realization can differ noticeably from :math:`\sigma^2`. To
# verify the Hessian itself, we also report the classic Laplace covariance
# rescaled to the known noise level.

best_parameters = calibrate(problem, data)
print("Least squares parameters:", best_parameters)

analytic = analytic_linear_posterior(problem, data)
classic_laplace = run_classic_laplace(problem, data, best_parameters)
rescaled_laplace = rescale_to_known_noise(
    classic_laplace, problem, data, best_parameters
)
print("Analytic covariance:\n", analytic.covariance)
print("Classic Laplace covariance:\n", classic_laplace.covariance)
print(
    "Classic Laplace covariance rescaled to the known noise:\n",
    rescaled_laplace.covariance,
)

###############################################################################
# DRAM calibration of the linear model
# ------------------------------------
# Both DRAM libraries start at the least squares solution and use the Laplace
# covariance, rescaled to the known noise level, as the initial proposal
# covariance. Each chain has 20,000 samples, including 2,000 burn-in samples
# that Dakota discards.

dram_runs = run_available_dram_studies(
    problem, data, best_parameters, rescaled_laplace.covariance
)
chains = {library: run.chain for library, run in dram_runs.items()}

###############################################################################
# Linear model comparison with the reference posterior
# ----------------------------------------------------
# The table reports, for each method, the relative error in the posterior
# mean, the relative Frobenius error in the covariance, and the
# Wasserstein-1 distance between each marginal and the reference marginal,
# divided by the reference standard deviation. For the Gaussian methods the
# statistics are computed from 200,000 samples of the Gaussian.

reference = compute_grid_posterior(
    problem, data, limits=limits_around(analytic, problem.bounds)
)
gaussians = {"analytic": analytic, "classic Laplace": classic_laplace}
comparison_gaussians = dict(gaussians, **{"Laplace, known sigma": rescaled_laplace})
print_table(compare_methods(comparison_gaussians, chains, reference))

plot_joint_posterior(reference, gaussians, chains, problem.true_parameters)

###############################################################################
# The marginal distributions of the analytic posterior and of the DRAM
# chains lie on the reference. The classic Laplace marginal is narrower
# because of its noise estimate. A chain with a small effective sample size
# (see the table below) gives a ragged histogram.

plot_marginals(reference, gaussians, chains)

###############################################################################
# Linear model sampling cost
# --------------------------
# The table lists, for each DRAM library, the number of chain samples
# requested (including burn-in), the burn-in samples, the retained samples,
# the model evaluations used, and the effective sample size (ESS) of each
# parameter. The ESS is estimated from the autocorrelation of the retained
# chain with Geyer's initial positive sequence. The last column is the number
# of model evaluations per effective sample of the less well sampled
# parameter.

if dram_runs:
    print_sampling_table(dram_runs)
