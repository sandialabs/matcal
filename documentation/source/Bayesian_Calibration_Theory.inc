Bayesian calibration with Markov chain Monte Carlo (MCMC) samples the
posterior distribution of Bayes' rule instead of approximating it. The
samples can represent skewed, curved and bounded posteriors that a Gaussian
cannot. The price is a large number of model evaluations, typically many
thousands, which usually limits MCMC to inexpensive models or to surrogates
(see :ref:`Surrogates:Surrogates`).

Likelihood and prior
^^^^^^^^^^^^^^^^^^^^
MatCal's Bayesian studies use the additive, Kennedy and O'Hagan form of the
discrepancy :cite:p:`kennedy2001bayesian`,

.. math::

   \mathbf{y} = \mathbf{m}(\mathbf{x}; \boldsymbol{\theta}) + \boldsymbol{\epsilon},
   \qquad \boldsymbol{\epsilon} \sim \mathcal{N}\left(\mathbf{0},
   \operatorname{diag}(\sigma_i^2)\right) ,

with a fixed but unknown :math:`\boldsymbol{\theta}` and known noise levels
:math:`\sigma_i`, which are set by the noise weighting of the objectives and
are not inferred. With residuals :math:`r_i = (m_i - y_i)/\sigma_i`, the log
likelihood is, up to a constant,

.. math::
   :label: eq_bayes_log_likelihood

   \log p(\mathsf{D} | \boldsymbol{\theta}) = -\frac{1}{2} \sum_i r_i^2 .

The prior is uniform over the parameter bounds, so the posterior is the
likelihood truncated to the bounds. This posterior describes the
uncertainty in the best fit parameters. It is the quantity approximated by
the classic Laplace method, and it narrows as data are added. It is not the
specimen-to-specimen parameter distribution estimated by the embedded
Laplace method.

Metropolis-Hastings sampling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The Metropolis-Hastings algorithm builds a Markov chain whose stationary
distribution is the posterior. From the current sample
:math:`\boldsymbol{\theta}_k` it proposes
:math:`\boldsymbol{\theta}' \sim \mathcal{N}(\boldsymbol{\theta}_k,
\mathsf{C})` with a proposal covariance :math:`\mathsf{C}`. It accepts the
proposal with probability

.. math::

   \alpha(\boldsymbol{\theta}_k, \boldsymbol{\theta}') = \min\left(1,
   \frac{p(\boldsymbol{\theta}' | \mathsf{D})}{p(\boldsymbol{\theta}_k | \mathsf{D})}\right) ,

and otherwise repeats the current sample. Only ratios of the posterior
appear, so the evidence :math:`p(\mathsf{D})` is never needed. Each step
costs one model evaluation (more with delayed rejection, below), and the
efficiency depends strongly on :math:`\mathsf{C}`. A proposal that is too small moves slowly, and one that
is too large is rarely accepted.

DRAM
^^^^
Delayed rejection adaptive Metropolis (DRAM) :cite:p:`haario2006dram`
combines two improvements that reduce the sensitivity to the proposal:

* **Adaptive Metropolis** :cite:p:`haario2001adaptive` periodically
  replaces :math:`\mathsf{C}` with a scaled sample covariance of the chain
  so far. The proposal learns the size, shape and correlation of the
  posterior.
* **Delayed rejection** does not immediately reject a proposal. It tries a
  second, smaller proposal, with an acceptance probability that preserves
  the stationary distribution. This improves mixing when the initial
  proposal is too large or the posterior is narrow in some directions.

Practical considerations
^^^^^^^^^^^^^^^^^^^^^^^^
* **Burn-in.** The first samples depend on the starting point and are
  discarded. Starting at a calibrated optimum shortens the burn-in.
* **Chain length.** Statistics computed from a chain have a Monte Carlo
  error that decreases as :math:`1/\sqrt{n_\text{eff}}`. The effective
  sample size :math:`n_\text{eff}` is smaller than the chain length because
  consecutive samples are correlated. Tails and higher moments need longer
  chains than the mean.
* **Proposal covariance.** A Laplace covariance is a good initial
  proposal; DRAM adapts it as the chain runs. A classic Laplace covariance
  can be off by a factor of two or more when its noise estimate is poor or
  the posterior is not Gaussian, so the adaptation matters.
* **Mixing.** Trace plots of each parameter should look like stationary
  noise with no long excursions. Repeating the chain with a different seed
  is a simple check of convergence.
