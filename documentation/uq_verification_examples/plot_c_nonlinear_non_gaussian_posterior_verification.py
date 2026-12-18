r"""
Non-Gaussian Posterior Verification: Saturating Model
=====================================================

This example shows where sampling-based Bayesian calibration improves on the
Laplace approximation. It is part of the verification example set for
uncertainty quantification. These examples demonstrate the behavior of the
tools; they are not meant to be used as templates for user MatCal files.

The model is nonlinear in its parameters,

.. math::

   y = a \left(1 - \exp\left(-b x\right)\right) ,

and the synthetic data are the model at :math:`a=2`, :math:`b=1` plus
independent Gaussian noise with standard deviation :math:`\sigma=0.05` at
only six points on :math:`x \in [0.1, 1]`. The data stop well before the
response saturates, so they constrain the initial slope :math:`a b` much
better than the saturation value :math:`a`. Large values of :math:`a` paired
with small values of :math:`b` fit almost as well as the truth. The posterior
is therefore curved and strongly skewed toward large :math:`a`, and its tail
is truncated by the flat prior on the bounds
:math:`a \in [0.5, 10]`, :math:`b \in [0.1, 5]`. Because the tail reaches
the upper bound of :math:`a`, the posterior depends on that bound: with
:math:`a \le 20` the posterior standard deviation of :math:`a` would be
1.11 instead of 0.94.

The Laplace approximation replaces this posterior with a Gaussian centered at
the least squares solution, with the covariance given by the curvature
there. It cannot represent the skewness, the curvature or the truncation.
DRAM samples the posterior itself, so with long enough chains it converges
to the grid reference. The chains used here resolve the bulk of the
posterior but not its far tail.

The example compares:

#. :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` at the least
   squares solution, also rescaled to the known noise level,
#. :func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`
   with the QUESO and MUQ libraries, and
#. a reference posterior evaluated on a 600 by 600 grid over the bounds.
"""

# sphinx_gallery_thumbnail_number = 1

###############################################################################
# Saturating problem setup
# ------------------------
# As in :ref:`uq_verification_examples/plot_a_linear_gaussian_posterior_verification:Gaussian Posterior Verification: Linear Model`, we first confirm
# that the weighted residuals sent to Dakota are :math:`(m - y)/\sigma`, as
# in the likelihood of the grid reference.

from includes.uq_verification_common import (
    NONLINEAR_PROBLEM,
    calibrate,
    check_residuals_are_noise_normalized,
    compute_grid_posterior,
    make_noisy_data,
    rescale_to_known_noise,
    run_available_dram_studies,
    run_classic_laplace,
)
from includes.uq_verification_plots import (
    compare_methods,
    fraction_outside_bounds,
    plot_joint_posterior,
    plot_marginals,
    print_sampling_table,
    print_table,
)

problem = NONLINEAR_PROBLEM
data = make_noisy_data(problem)
check_residuals_are_noise_normalized(problem, data, problem.true_parameters)

###############################################################################
# Saturating model calibration and Laplace approximation
# ------------------------------------------------------

best_parameters = calibrate(problem, data)
print("Least squares parameters:", best_parameters)

classic_laplace = run_classic_laplace(problem, data, best_parameters)
rescaled_laplace = rescale_to_known_noise(
    classic_laplace, problem, data, best_parameters
)
print("Laplace covariance rescaled to the known noise:\n", rescaled_laplace.covariance)

###############################################################################
# DRAM calibration of the saturating model
# ----------------------------------------
# Both DRAM libraries start at the least squares solution with the Laplace
# covariance as the initial proposal covariance. The adaptive part of DRAM
# then learns the larger, correlated posterior spread. Each chain has 20,000
# samples, including 2,000 burn-in samples that Dakota discards.

dram_runs = run_available_dram_studies(
    problem, data, best_parameters, rescaled_laplace.covariance
)
chains = {library: run.chain for library, run in dram_runs.items()}

###############################################################################
# Saturating model comparison with the reference posterior
# --------------------------------------------------------
# The metrics are the same as in the linear example. For a Gaussian
# approximation of a skewed posterior we expect errors in the mean and
# covariance and large Wasserstein-1 distances. The DRAM chains reduce the
# mean and Wasserstein-1 errors substantially, but their covariance errors
# remain large: with effective sample sizes of a few hundred they rarely
# visit the long tail toward large :math:`a`, which dominates the variance.

reference = compute_grid_posterior(problem, data)
print("Reference posterior mean:", reference.mean)
print("Reference posterior covariance:\n", reference.covariance)

gaussians = {
    "classic Laplace": classic_laplace,
    "Laplace, known sigma": rescaled_laplace,
}
print_table(compare_methods(gaussians, chains, reference))

###############################################################################
# The Gaussian also places probability outside the parameter bounds, which a
# user would have to discard or reassign when sampling from it.

for name, gaussian in gaussians.items():
    samples = gaussian.sample(200000, seed=1)
    print(
        f"{name}: fraction of samples outside the bounds = "
        f"{fraction_outside_bounds(samples, problem.bounds):.4f}"
    )

###############################################################################
# The joint posterior, shown with its 50 %, 90 % and 99 % credible region
# contours, follows a curved ridge of nearly equal fits. The
# Laplace ellipses are centered at the least squares solution, below the
# posterior mean in :math:`a`, and miss the long tail toward large :math:`a`.

plot_joint_posterior(reference, gaussians, chains, problem.true_parameters)

###############################################################################
# The marginal of :math:`a` shows the skewness most clearly.

plot_marginals(reference, gaussians, chains)

###############################################################################
# Saturating model sampling cost
# ------------------------------
# The table lists, for each DRAM library, the number of chain samples
# requested (including burn-in), the burn-in samples, the retained samples,
# the model evaluations used, and the effective sample size (ESS) of each
# parameter. The ESS is estimated from the autocorrelation of the retained
# chain with Geyer's initial positive sequence. The last column is the number
# of model evaluations per effective sample of the less well sampled
# parameter.

if dram_runs:
    print_sampling_table(dram_runs)
