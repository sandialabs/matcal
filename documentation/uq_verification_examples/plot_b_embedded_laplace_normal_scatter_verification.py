r"""
Embedded Laplace Verification: Multivariate Normal Parameter Scatter
====================================================================

This example verifies that :class:`~matcal.core.parameter_studies.LaplaceStudy`
recovers a known multivariate normal distribution of parameters from repeat
data. It is part of the verification example set for uncertainty
quantification. These examples demonstrate the behavior of the tools; they
are not meant to be used as templates for user MatCal files.

The setup follows the linear illustration of :cite:`jones2026laplace`. Each
of :math:`n_r = 32` synthetic specimens has its own parameters drawn from

.. math::

   \boldsymbol{\theta} \sim \mathcal{N}\left(
   \begin{bmatrix} 2.0 \\ 1.0 \end{bmatrix},
   \alpha \begin{bmatrix} 0.4 & 0.05 \\ 0.05 & 0.1 \end{bmatrix}\right),
   \quad \alpha = 0.1 ,

and its data are the linear model :math:`y = a x + b` at 50 points plus
measurement noise with :math:`\sigma = 0.01`. The embedded Laplace method is
exact for models that are linear in their parameters, so its parameter
covariance should match the sample covariance of the 32 draws up to the
effect of the measurement noise.

This question differs from the one answered by the Bayesian calibration
examples. There, the parameters are fixed but unknown and the posterior
narrows as data are added. Here, the parameters vary from specimen to
specimen and the goal is the distribution of that variation, which does not
narrow with more data. The DRAM studies in MatCal use an additive noise
likelihood and so estimate the former, not the latter.

We run the study twice: once with the known noise level and once with the
noise estimated from the residuals with
:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`.
"""

# sphinx_gallery_thumbnail_number = 1

###############################################################################
# Generate the repeat data
# ------------------------

import numpy as np
from includes.uq_verification_common import (
    GaussianPosterior,
    draw_parameter_scatter,
    embedded_linear_model,
    make_repeat_data,
    run_embedded_laplace,
)
from includes.uq_verification_plots import plot_push_forward

population_mean = np.array([2.0, 1.0])
population_covariance = 0.1 * np.array([[0.4, 0.05], [0.05, 0.1]])
noise_standard_deviation = 0.01
bounds = {"a": (0.0, 4.0), "b": (-1.0, 3.0)}

thetas = draw_parameter_scatter(population_mean, population_covariance, 32, seed=11)
data = make_repeat_data(thetas, noise_standard_deviation, seed=12)
sample_covariance = np.cov(thetas, rowvar=False)

###############################################################################
# Run the embedded Laplace studies
# --------------------------------
# For a model that is linear in its parameters, the least squares solution
# is the mean of the specimen parameters, so we use the sample mean of the
# draws as the study center. For a nonlinear model the center must come from
# a calibration to all repeats.

center = np.mean(thetas, axis=0)
known_noise_results = run_embedded_laplace(
    data, center, bounds, noise_standard_deviation
)
estimated_noise_results = run_embedded_laplace(data, center, bounds)

print(
    "Estimated noise standard deviation:",
    estimated_noise_results.estimated_noise_standard_deviation,
)

###############################################################################
# The estimate is within 1 % of the noise level :math:`\sigma = 0.01` used to
# generate the data.

###############################################################################
# Compare the covariances
# -----------------------
# We compare the linear algebra estimate and the fitted covariance from each
# study with the sample covariance of the parameter draws, using the relative
# Frobenius norm error. The 32 draws are a finite sample, so their sample
# covariance itself differs from the population covariance used to generate
# them; the Laplace study can only recover the sample covariance.


def relative_error(covariance):
    return np.linalg.norm(covariance - sample_covariance) / np.linalg.norm(
        sample_covariance
    )


print("Sample covariance of the draws:\n", sample_covariance)
print(
    "Relative difference between the sample and population covariance: "
    f"{relative_error(population_covariance):.3e}"
)
for label, results in (
    ("known noise", known_noise_results),
    ("estimated noise", estimated_noise_results),
):
    for key in ("estimated_parameter_covariance", "fitted_parameter_covariance"):
        covariance = results.outcome[key]
        print(f"{label}, {key}: relative error = {relative_error(covariance):.3e}")
        print(covariance)

###############################################################################
# The linear algebra estimate matches the sample covariance, computed with
# the :math:`n_r - 1` normalization. The fitted covariance maximizes a
# likelihood and so corresponds to the population (maximum likelihood)
# normalization by :math:`n_r`. Compared with the sample covariance with that
# normalization, the fitted covariance agrees closely:

population_normalized = sample_covariance * (len(thetas) - 1) / len(thetas)
fitted_error = np.linalg.norm(
    estimated_noise_results.fitted_parameter_covariance - population_normalized
) / np.linalg.norm(population_normalized)
print(f"Fitted covariance vs. n_r-normalized sample covariance: {fitted_error:.3e}")

###############################################################################
# Push-forward predictions
# ------------------------
# Sampling the parameter distribution and evaluating the model gives a band
# of predictions. With the embedded formulation the band covers the
# specimen-to-specimen variation in the data, not only the uncertainty in the
# mean response.

fitted = GaussianPosterior(center, estimated_noise_results.fitted_parameter_covariance)
coverage = plot_push_forward(embedded_linear_model, data, fitted)
print(f"Fraction of the data points inside the 95 % band: {coverage:.3f}")
