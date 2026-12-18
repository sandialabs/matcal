MatCal provides both Laplace approximations as studies in
:mod:`~matcal.core.parameter_studies`:

* :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` computes the
  classic approximation of Eq. :eq:`eq_laplace_classic_posterior`.
* :class:`~matcal.core.parameter_studies.LaplaceStudy` computes the embedded
  approximation of Eqs. :eq:`eq_laplace_output_covariance` through
  :eq:`eq_laplace_fit`.

Both studies are run after a calibration. They evaluate the models only at
a finite-difference stencil around the calibrated parameters, so they cost a
small, fixed number of model evaluations. They do not move the center, so
the quality of the result depends on the calibration having converged to
the objective minimum.

Using the studies
^^^^^^^^^^^^^^^^^
A typical embedded Laplace study is set up as follows:

.. code-block:: python

   laplace = LaplaceStudy(parameters)
   laplace.add_evaluation_set(model, objective, data)
   laplace.set_parameter_center(**calibrated_parameters)
   laplace.set_estimate_noise()          # or laplace.set_noise_estimate(0.5)
   results = laplace.launch()

   samples = sample_multivariate_normal(
       1000, results.mean.to_list(), results.fitted_parameter_covariance,
       seed=12345, param_names=results.parameter_order)

``fitted_parameter_covariance`` is ``None`` if the covariance fit fails; use
``estimated_parameter_covariance`` in that case. The seed must be a positive
integer. The embedded study uses the raw residuals of every evaluation,
which objectives marked with ``set_as_large_data_sets_objective`` do not
keep, so do not use that option with it.

The study methods are:

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_parameter_center`
    Sets the calibrated parameters. All parameters must be given.

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_step_size`
    Sets the relative finite-difference step. The default is
    :math:`10^{-3}`.

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_noise_estimate`
    Sets the noise standard deviation :math:`\sigma` used by the embedded
    study. The default is zero, which attributes all of the scatter in the
    repeats to the parameters.

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`
    Estimates :math:`\sigma` from the residuals instead (see below). Calling
    :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_noise_estimate`
    afterwards turns the estimate off again.

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_calibrate_covariance`
    Turns the covariance fit of Eq. :eq:`eq_laplace_fit` on (the default) or
    off.

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_initial_covariance_estimator`
    Selects the linear algebra estimate of the parameter covariance (see
    below).

:meth:`~matcal.core.parameter_studies.LaplaceStudy.set_use_hessian`
    Also evaluates the full residual Hessian stencil. This only changes the
    diagnostic ``objective_hessian`` result.

:meth:`~matcal.core.parameter_studies.LaplaceStudy.update_laplace_estimate`
    Recomputes the covariances with a new noise level after the study has
    run, without new model evaluations.

The embedded study returns the following results:

* ``mean``: the center;
* ``parameter_order``: the parameter order of the covariance matrices;
* ``estimated_parameter_covariance``: the linear algebra estimate;
* ``fitted_parameter_covariance``: the fitted covariance. It is present only
  if the fit is enabled, and it is ``None`` if the fit failed;
* ``estimated_noise_standard_deviation``: present only if the noise is
  estimated;
* ``residuals`` and ``residuals_gradient``: the center residuals and their
  sensitivities;
* ``objective_hessian`` and ``objective_hessian_type``: diagnostics.

The classic study returns ``mean``, ``objective_gradient``,
``parameter_order``, ``hessian``,
``standard_deviation`` and ``estimated_parameter_covariance``.

:func:`~matcal.core.parameter_studies.sample_multivariate_normal` draws
parameter samples from either result, for example to push them forward
through a :class:`~matcal.core.parameter_studies.ParameterStudy` for
validation. The samples are not truncated to the parameter bounds. Samples
outside the bounds must be discarded or handled by the user.

Implementation details and deviations from the theory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The implementation follows :cite:t:`jones2026laplace` with the following
differences and details.

Finite differences
    The sensitivities :math:`\mathsf{A}` are central differences with step
    :math:`h_i = s \max(|\theta^*_i|, 1)` in the units of each parameter,
    where :math:`s` is the relative step size. The gradient stencil needs
    :math:`2 n_\theta + 1` evaluations. The full Hessian stencil, used by the
    classic study and by
    :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_use_hessian`,
    needs :math:`2 n_\theta^2 + 1`. Every stencil point must lie inside the
    parameter bounds. There is no one-sided fallback near a bound, so move
    the bound or reduce the step if the center is close to it. The paper
    suggests choosing the step so that the induced output change exceeds the
    noise level.

Residuals used by the embedded study
    :class:`~matcal.core.parameter_studies.LaplaceStudy` uses the raw
    residuals, model minus data, in the units of the data. Objective
    weights, data conditioning and residual normalization do not affect the
    covariance, and a single :math:`\sigma` applies to all fields. Combine
    fields with very different units or noise levels with care.

    Only objectives with one QoI or with an independent field (for example
    :class:`~matcal.core.objective.CurveBasedInterpolatedObjective`) are
    accepted. Curve data are interpolated to a common independent variable
    grid per state, spanning the data range with the mean number of points
    of the repeats. The repeats of every model, objective and state are
    then stacked so that repeat :math:`j` of each is treated as one
    realization. When repeat counts differ, the missing realizations are
    padded with zero residuals by design. Those entries contribute no
    scatter, which lowers the estimated variance of the corresponding
    outputs.

Sensitivities
    :math:`\mathsf{A}` is taken from the first repeat, as in
    Eq. :eq:`eq_laplace_hessian`. The model derivative does not depend on
    the data, so all repeats share it.

Initial covariance estimate
    The output covariance is the sample covariance of the center residuals.
    :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_initial_covariance_estimator`
    selects how :math:`\mathsf{A} \boldsymbol{\Sigma}_{\boldsymbol{\theta}}
    \mathsf{A}^T = \boldsymbol{\Sigma}_{\mathbf{y}} - \sigma^2 \mathbf{I}`
    is solved:

    * ``"least_squares"`` (the default) solves for the
      :math:`n_\theta (n_\theta + 1) / 2` independent entries of the
      symmetric :math:`\boldsymbol{\Sigma}_{\boldsymbol{\theta}}` in the least
      squares sense over all entries of the output covariance. It needs more
      repeats than parameters, which the study checks before running any
      evaluations. It raises an error if some parameter combinations cannot
      be identified, listing those directions.
    * ``"svd_pinv"`` and ``"svd_inverse"`` implement
      Eq. :eq:`eq_laplace_initial_covariance` with a pseudoinverse or an
      inverse, using the leading :math:`n_\theta` singular vectors of
      :math:`\boldsymbol{\Sigma}_{\mathbf{y}} - \sigma^2 \mathbf{I}`.
      ``"svd_pinv"`` accepts non-unique estimates, while ``"svd_inverse"``
      raises an error when the leading singular values are near zero.
      ``"least_squares"`` with a regularization greater than zero also
      accepts non-unique estimates.

    Options add Tikhonov regularization to the least squares solve and
    project the result onto the positive semi-definite matrices.

Noise estimate
    The paper estimates :math:`\sigma^2` from the trailing eigenvalues of
    :math:`\boldsymbol{\Sigma}_{\mathbf{y}}`. With a sample covariance from
    :math:`n_r` repeats, :math:`\boldsymbol{\Sigma}_{\mathbf{y}}` has rank
    at most :math:`n_r - 1`, so for typical data with :math:`n_y \gg n_r`
    those eigenvalues are zero and carry no information. Instead,
    :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_estimate_noise`
    uses the residuals directly. Under the linearized model, removing the
    repeat mean and projecting out the column space of :math:`\mathsf{A}`
    leaves only noise, because
    :math:`(\mathbf{I} - \mathsf{P}_{\mathsf{A}})(\mathsf{A}\boldsymbol{\xi} +
    \boldsymbol{\eta}) = (\mathbf{I} - \mathsf{P}_{\mathsf{A}})\boldsymbol{\eta}`.
    The estimate is

    .. math::

       \hat{\sigma}^2 = \frac{\left\| (\mathbf{I} - \mathsf{P}_{\mathsf{A}})
       (\mathsf{R} - \bar{\mathsf{R}}) \right\|_F^2}
       {(n_y - \operatorname{rank} \mathsf{A})(n_r - 1)} ,

    where :math:`\bar{\mathsf{R}}` is the mean over repeats and
    :math:`\mathsf{P}_{\mathsf{A}}` is the orthogonal projection onto the
    column space of :math:`\mathsf{A}`. It is unbiased under the assumptions
    of the theory and needs at least two repeats. Interpolating curve data
    to a common grid slightly correlates the noise, and model form error
    outside the span of :math:`\mathsf{A}` is counted as noise.

Covariance fit
    The fit of Eq. :eq:`eq_laplace_fit` holds :math:`\sigma` fixed at the
    given or estimated value and optimizes only
    :math:`\boldsymbol{\Sigma}_{\boldsymbol{\theta}}`. It uses SciPy's
    Nelder-Mead method with a tolerance of :math:`10^{-3}`, starting from
    the linear algebra estimate in the log-variance and arctanh-correlation
    variables. Candidates whose parameter covariance or predictive
    covariance is not positive definite are rejected, so the fitted
    covariance can always be sampled. An initial estimate that is not
    positive definite is first projected by raising its eigenvalues to a
    small fraction of the largest one. The predictive covariance is inverted
    with a pseudoinverse.

    The residuals in the fit are not centered over the repeats, and the
    trace term is averaged over :math:`n_r`. For a well-centered fit, the
    result is therefore close to the maximum likelihood (population)
    covariance. When :math:`\sigma^2` is small compared with the parameter
    scatter, it is smaller than the sample covariance used by the initial
    estimate by about :math:`(n_r - 1)/n_r`, which is visible in
    :ref:`uq_verification_examples/plot_b_embedded_laplace_normal_scatter_verification:Embedded Laplace Verification: Multivariate Normal Parameter Scatter`.
    The optimizer's convergence status is not checked, and a zero noise
    level is replaced by :math:`10^{-12}` to keep the predictive covariance
    invertible.

Objective Hessian
    The embedded study also reports the Gauss-Newton objective Hessian
    :math:`2 \mathsf{A}^T \mathsf{A}`, or the full residual Hessian with
    :meth:`~matcal.core.parameter_studies.LaplaceStudy.set_use_hessian`.
    These are diagnostics. They are not used in the embedded covariance and
    are not scaled by :math:`\sigma^2`.

Classic study
    :class:`~matcal.core.parameter_studies.ClassicLaplaceStudy` always
    evaluates the full Hessian stencil. It uses the weighted, conditioned
    and normalized calibration residuals, flattened over all repeats. It
    does not take a noise level: it estimates :math:`\hat{\sigma}` as the
    standard deviation of the center residuals and returns
    :math:`2 \hat{\sigma}^2 \mathsf{H}_{\Phi}^{-1}`, where
    :math:`\mathsf{H}_{\Phi}` is the finite-difference Hessian of the sum of
    squared residuals. For a single field with a uniform weight and
    :math:`n_r` repeats, the Gauss-Newton Hessian gives
    :math:`\hat{\sigma}^2 (\mathsf{A}^T \mathsf{A})^{-1}/n_r` in the units
    of the raw residuals, independent of the weight. With several fields,
    objectives or states the residuals are scaled differently by their
    weights and normalization, so the result depends on the relative weights.
    If the Hessian is
    singular, the study logs a warning and returns a matrix of ones.
