The theory in this section follows :cite:t:`jones2026laplace`. It starts from
the least squares calibration that MatCal users already perform, connects it
to Bayesian calibration, and then develops the classic and embedded Laplace
approximations of the parameter posterior.

Data and least squares calibration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
A model :math:`\mathbf{m}` with parameters :math:`\boldsymbol{\theta}`
produces outputs :math:`\tilde{\mathbf{y}}` as a function of inputs
:math:`\mathbf{x}`:

.. math::

   \tilde{\mathbf{y}} = \mathbf{m}(\mathbf{x}; \boldsymbol{\theta}) .

The experimental data :math:`\mathsf{D} = (\mathsf{X}, \mathsf{Y})` are
input-output pairs. When an experiment is repeated on :math:`n_r` specimens,
:math:`\mathsf{Y}` has dimensions :math:`n_y \times n_r`, where :math:`n_y` is
the number of outputs per repeat. The least squares calibration

.. math::
   :label: eq_laplace_least_squares

   \boldsymbol{\theta}^* = \operatorname{argmin}_{\boldsymbol{\theta}}
   \Phi(\boldsymbol{\theta}) \equiv
   \operatorname{argmin}_{\boldsymbol{\theta}}
   \frac{1}{2} \operatorname{tr}\left(\mathsf{R}^T \mathsf{W} \mathsf{R}\right),
   \qquad
   \mathsf{R} = \mathbf{m}(\mathsf{X}; \boldsymbol{\theta}) - \mathsf{Y},

finds the best fit parameters :math:`\boldsymbol{\theta}^*` from the
residuals :math:`\mathsf{R}`, whose columns are the residuals of the
:math:`n_r` repeats. MatCal defines the residual as the model minus
the data. :cite:t:`jones2026laplace` use the opposite sign, which changes
none of the covariances below. The weight :math:`\mathsf{W} =
\boldsymbol{\Sigma}_{\mathbf{y}}^{-1}` is the precision of the outputs, as in
generalized least squares.

Bayesian calibration and the embedded error model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The data are related to the model through two sources of discrepancy:

.. math::
   :label: eq_laplace_embedded_model

   \mathbf{y} \approx \mathbf{m}(\mathbf{x}; \bar{\boldsymbol{\theta}} +
   \boldsymbol{\xi}) + \boldsymbol{\eta} .

Here :math:`\boldsymbol{\eta}` is uncorrelated, irreducible measurement
noise and :math:`\boldsymbol{\xi}` is a correlated variation of the
parameters, for example from specimen-to-specimen material variability. We
assume the noise is mean-zero, independent, identically distributed and
normal, :math:`\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma^2
\mathbf{I})`, and in the simplest case that :math:`\boldsymbol{\xi}` is also
normal, so that

.. math::

   \boldsymbol{\theta} \equiv \bar{\boldsymbol{\theta}} + \boldsymbol{\xi}
   \sim \mathcal{N}(\bar{\boldsymbol{\theta}}, \boldsymbol{\Sigma}_{\boldsymbol{\theta}}) .

The mean :math:`\bar{\boldsymbol{\theta}}` and covariance
:math:`\boldsymbol{\Sigma}_{\boldsymbol{\theta}}` converge as data are
added, while the distribution itself keeps a finite width. This embedded
error formulation :cite:p:`sargsyan2015statistical,sargsyan2019embedded`
differs from the additive Kennedy and O'Hagan discrepancy
:cite:p:`kennedy2001bayesian`, which places all of the discrepancy outside
the model as in
:math:`\mathbf{y} = \mathbf{m}(\mathbf{x}; \boldsymbol{\theta}^*) +
\boldsymbol{\epsilon}`. In the additive form the parameter uncertainty
shrinks to zero as more data are collected.

Bayes' rule relates the posterior distribution of the parameters to the
likelihood :math:`p(\mathsf{D}|\boldsymbol{\theta})`, the prior
:math:`p(\boldsymbol{\theta})` and the evidence :math:`p(\mathsf{D})`:

.. math::

   p(\boldsymbol{\theta} | \mathsf{D}) =
   \frac{p(\mathsf{D} | \boldsymbol{\theta})}{p(\mathsf{D})}
   p(\boldsymbol{\theta}) .

With an uninformative (constant) prior, the posterior is proportional to the
likelihood. The Gaussian likelihood that corresponds to the least squares
objective is

.. math::
   :label: eq_laplace_likelihood

   L_{\mathsf{D}}(\boldsymbol{\theta}) =
   \frac{1}{\sqrt{(2\pi)^{n_y n_r} (\det \boldsymbol{\Sigma}_{\mathbf{y}})^{n_r}}}
   \exp\left(-\frac{1}{2} \operatorname{tr}\left(\mathsf{R}^T
   \boldsymbol{\Sigma}_{\mathbf{y}}^{-1} \mathsf{R}\right)\right) ,

so that

.. math::

   -2 \log L_{\mathsf{D}} = n_y n_r \log(2\pi) + n_r \log \det
   \boldsymbol{\Sigma}_{\mathbf{y}} + \operatorname{tr}\left(\mathsf{R}^T
   \boldsymbol{\Sigma}_{\mathbf{y}}^{-1} \mathsf{R}\right) .

The first two terms do not depend on :math:`\boldsymbol{\theta}` and the last
is twice the weighted sum of squared errors :math:`\Phi`. Maximizing the
likelihood is therefore the same as the least squares calibration.

Classic Laplace approximation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Obtaining the moments of the posterior analytically is difficult because the
model is nonlinear in its parameters. The Laplace approximation
:cite:p:`tierney1986accurate` expands :math:`\Phi` in a Taylor series about
the optimum,

.. math::

   \Phi \approx \Phi(\boldsymbol{\theta}^*) +
   \underbrace{\partial_{\boldsymbol{\theta}} \Phi(\boldsymbol{\theta}^*)}_{\mathbf{0}}
   \Delta \boldsymbol{\theta} + \frac{1}{2}
   \Delta \boldsymbol{\theta}^T \mathsf{H} \Delta \boldsymbol{\theta},
   \qquad \Delta \boldsymbol{\theta} = \boldsymbol{\theta} - \boldsymbol{\theta}^* ,

where the gradient vanishes at the optimum. The Hessian is

.. math::
   :label: eq_laplace_hessian

   \mathsf{H} \equiv \partial_{\boldsymbol{\theta}} \partial_{\boldsymbol{\theta}} \Phi
   = n_r \mathsf{A}^T \mathsf{W} \mathsf{A} +
   \partial^2_{\boldsymbol{\theta}} \mathbf{m} \cdot \mathsf{W} \sum_{k=1}^{n_r} \mathsf{R}_k
   \approx n_r \mathsf{A}^T \mathsf{W} \mathsf{A},
   \qquad \mathsf{A} \equiv \partial_{\boldsymbol{\theta}} \mathbf{m}(\mathsf{X}_0;
   \boldsymbol{\theta}^*) ,

with the parameter sensitivities :math:`\mathsf{A}` evaluated for the first
repeat :math:`\mathsf{X}_0`, which all repeats share, and :math:`\mathsf{R}_k`
the residuals of repeat :math:`k`. :cite:t:`jones2026laplace` define the
Hessian with an extra factor of :math:`1/2`; here :math:`\mathsf{H}` is the
precision of the Gaussian approximation directly. The second term can be dropped when the
residuals are small or the model is linear in its parameters; the result is
the Gauss-Newton approximation. Using the Hessian as a precision gives the
Gaussian approximation of the posterior

.. math::
   :label: eq_laplace_classic_posterior

   p(\boldsymbol{\theta} | \mathsf{D}) \approx
   \mathcal{N}\left(\boldsymbol{\theta}; \boldsymbol{\theta}^*, \mathsf{H}^{-1}\right) .

For uncorrelated noise, :math:`\mathsf{W} = \mathbf{I}/\sigma^2` and the
covariance is :math:`\sigma^2 (\mathsf{A}^T \mathsf{A})^{-1}/n_r`. This classic
form describes the uncertainty in the best fit parameters due to noise and
limited data, and it shrinks as data are added.

Embedded Laplace approximation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The embedded Laplace method treats the parameters as random variables,
:math:`\boldsymbol{\theta} = \bar{\boldsymbol{\theta}} + \boldsymbol{\xi}`,
and estimates their distribution from repeat data. The mean is taken as the
least squares solution, :math:`\bar{\boldsymbol{\theta}} =
\boldsymbol{\theta}^*`. Linearizing the model about it gives

.. math::

   \mathsf{R} \equiv \mathbf{m}(\mathsf{X}; \boldsymbol{\theta}^*) - \mathsf{Y}
   \approx -\left(\mathsf{A} \boldsymbol{\xi} + \boldsymbol{\eta}\right) ,

and, because :math:`\boldsymbol{\xi}` and :math:`\boldsymbol{\eta}` are
independent Gaussians, the output covariance is

.. math::
   :label: eq_laplace_output_covariance

   \boldsymbol{\Sigma}_{\mathbf{y}} \approx \mathsf{A}
   \boldsymbol{\Sigma}_{\boldsymbol{\theta}} \mathsf{A}^T + \sigma^2 \mathbf{I} .

The term :math:`\mathsf{A} \boldsymbol{\Sigma}_{\boldsymbol{\theta}}
\mathsf{A}^T` has rank at most :math:`n_\theta`, the number of parameters,
which is usually much smaller than :math:`n_y`. The output covariance
therefore splits into an :math:`n_\theta`-dimensional subspace that holds
the parameter variation and its complement, which holds only noise. With
the eigendecomposition :math:`\boldsymbol{\Sigma}_{\mathbf{y}} = \mathsf{U}
\mathsf{D} \mathsf{U}^T`, the paper estimates :math:`\sigma^2` from the
smallest eigenvalues and solves for the parameter covariance from the
largest :math:`n_\theta` eigenpairs,

.. math::
   :label: eq_laplace_initial_covariance

   \boldsymbol{\Sigma}_{\boldsymbol{\theta}} =
   (\check{\mathsf{U}}^T \mathsf{A})^{-1} \check{\mathsf{D}}
   (\check{\mathsf{U}}^T \mathsf{A})^{-T},
   \qquad
   \check{\mathsf{U}} = \mathsf{U}_{:, 1:n_\theta},
   \quad
   \check{\mathsf{D}} = \mathsf{D}_{1:n_\theta, 1:n_\theta} - \sigma^2 \mathbf{I},

where the output covariance is estimated by the sample covariance of the
repeat residuals, :math:`\boldsymbol{\Sigma}_{\mathbf{y}} \approx
\frac{1}{n_r - 1} (\mathsf{R} - \bar{\mathsf{R}}) (\mathsf{R} - \bar{\mathsf{R}})^T`
with :math:`\bar{\mathsf{R}}` the mean over the repeats, and a pseudoinverse of
:math:`\check{\mathsf{U}}^T \mathsf{A}` is used for numerical conditioning.

This linear algebra estimate can then be refined by maximizing the
posterior predictive density of the linearized model over the covariance,

.. math::
   :label: eq_laplace_fit

   \boldsymbol{\Sigma}_{\boldsymbol{\theta}}, \sigma =
   \operatorname{argmin}_{\boldsymbol{\Sigma}_{\boldsymbol{\theta}} \succeq 0, \sigma \ge 0}
   \left( n_r \log \det \boldsymbol{\Sigma}_{\mathbf{y}} +
   \operatorname{tr}\left(\mathsf{R}^T \boldsymbol{\Sigma}_{\mathbf{y}}^{-1}
   \mathsf{R}\right) \right),
   \qquad
   \boldsymbol{\Sigma}_{\mathbf{y}} = \mathsf{A}
   \boldsymbol{\Sigma}_{\boldsymbol{\theta}} \mathsf{A}^T + \sigma^2 \mathbf{I} ,

with :math:`\boldsymbol{\theta} = \boldsymbol{\theta}^*` held fixed. (MatCal
also holds :math:`\sigma` fixed and optimizes only
:math:`\boldsymbol{\Sigma}_{\boldsymbol{\theta}}`; see the implementation
details.) The second term is the weighted sum of squared errors and the first regularizes
it against overly broad distributions. To keep the optimization well
conditioned, the covariance is decomposed into variances
:math:`\varsigma_i^2` and a correlation matrix
:math:`\boldsymbol{\Xi}` with off-diagonal coefficients
:math:`\rho_{ij}`,

.. math::

   \left[\boldsymbol{\Sigma}_{\boldsymbol{\theta}}\right]_{ij} =
   \varsigma_i \left[\boldsymbol{\Xi}\right]_{ij} \varsigma_j ,

and the optimization variables are :math:`\log \varsigma_i^2` and
:math:`\operatorname{arctanh} \rho_{ij}`, which are unconstrained.

Samples :math:`\boldsymbol{\theta}_a \sim \mathcal{N}(\boldsymbol{\theta}^*,
\boldsymbol{\Sigma}_{\boldsymbol{\theta}})` pushed forward through the model
produce an ensemble of predictions that covers the variation seen in the
calibration data, which is the main goal of the method.

Exactness for linear models
^^^^^^^^^^^^^^^^^^^^^^^^^^^
For a model that is linear in its parameters, :math:`\mathbf{m}(\mathsf{X})
= \mathsf{A}(\mathsf{X}) \boldsymbol{\theta}`, the linearization is exact.
The least squares solution is the mean parameter,
:math:`\boldsymbol{\theta}^* = \bar{\boldsymbol{\theta}}`, the expected
residual is zero, and, if the noise and parameter variations are
uncorrelated,

.. math::

   \boldsymbol{\Sigma}_{\mathbf{y}} = \mathsf{A}
   \boldsymbol{\Sigma}_{\boldsymbol{\theta}} \mathsf{A}^T + \sigma^2
   \mathbf{I}

holds without approximation. The embedded Laplace method then recovers
:math:`\boldsymbol{\Sigma}_{\boldsymbol{\theta}}` up to the sampling error of
the finite number of repeats, as shown in
:ref:`uq_verification_examples/plot_b_embedded_laplace_normal_scatter_verification:Embedded Laplace Verification: Multivariate Normal Parameter Scatter`.
Likewise, the classic Laplace approximation is the exact posterior of a
linear model with Gaussian noise and a flat prior, as shown in
:ref:`uq_verification_examples/plot_a_linear_gaussian_posterior_verification:Gaussian Posterior Verification: Linear Model`.

Limitations
^^^^^^^^^^^
The Laplace approximation is a Gaussian. It cannot represent skewed,
curved or multimodal posteriors, and it can place probability outside the
parameter bounds or in physically inadmissible regions. Its accuracy
depends on how well a quadratic represents the log posterior over the
region that holds most of the probability. The embedded method also
requires repeat data to separate the parameter variation from the noise,
and the paper reports it to be fairly robust to moderate model form error,
although that robustness has limits.
