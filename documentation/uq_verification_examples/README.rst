Uncertainty Quantification Verification Examples
------------------------------------------------
These examples verify MatCal's uncertainty quantification tools against
problems with known answers. They use inexpensive two-parameter Python
models so that a reference posterior can be computed by brute force on a
grid. They are not meant to be used as templates for user MatCal files.

``plot_a_linear_gaussian_posterior_verification.py``
    A linear model with Gaussian noise, for which the posterior is exactly
    multivariate normal. The classic Laplace approximation, QUESO DRAM and
    MUQ DRAM are compared with the analytic and grid posteriors.

``plot_b_embedded_laplace_normal_scatter_verification.py``
    Repeat data from specimens whose parameters follow a known multivariate
    normal distribution. The embedded Laplace study is compared with the
    sample covariance of the parameters, with the noise level both known and
    estimated.

``plot_c_nonlinear_non_gaussian_posterior_verification.py``
    A saturating model with sparse, noisy data, for which the posterior is
    curved, skewed and truncated by the bounds. The Laplace approximation
    and both DRAM libraries are compared with the grid posterior.

``plot_d_variational_inference_family_verification.py``
    A model whose residuals are quadratic in its parameters, with a
    correlated, skewed posterior truncated by a bound. The normal, uniform
    and beta families of the variational inference study, with full and
    diagonal dependence, are compared with the Laplace approximation and
    the grid posterior.
