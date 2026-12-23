**********
Surrogates
**********

For complex physics simulations or characterization tests, the cost of model
evaluations can make direct calibration, optimization, uncertainty
quantification, or parameter studies impractical. Surrogate models provide a
lower-cost approximation of an expensive model response. Once trained, a
surrogate can often be evaluated many times at a small fraction of the cost of
the original model.

A surrogate model approximates a relationship of the form

.. math::

   y = f(x),

where :math:`x` is a vector of input parameters and :math:`y` is a model
response. In MatCal, :math:`x` is usually a vector of calibration or design
parameters, such as material parameters, geometric dimensions, or boundary
condition values. The response :math:`y` may be a single scalar value, but it is
often a vector-valued response, such as a force-displacement curve, a temperature
history, or a spatial field sampled at many locations.

.. note::

   Once a surrogate has been built, it can be used directly in any MatCal
   calibration, optimization, or uncertainty-quantification study by wrapping
   it with :class:`~matcal.core.models.MatCalSurrogateModel`.  See
   :ref:`MatCalSurrogateModel Section` in the *MatCal Features and Objects*
   chapter for a worked example and usage details.

MatCal provides three surrogate-modeling workflows:

* **Fixed-sample surrogates**, built from an existing set of model evaluations.
  These are created with :class:`matcal.core.surrogates.SurrogateGenerator`.

* **Adaptive surrogates**, where MatCal chooses new training samples
  iteratively based on surrogate error estimates and sampling rules. These are
  implemented in :mod:`matcal.core.adaptive_surrogates`.

* **Pre-trained surrogates**, ready-to-use surrogate models that have already
  been trained on a specific model, geometry, and material. These are only
  included in ``site_matcal`` installations and are described at the end of this
  chapter.

Fixed-Sample Surrogates
=======================

Fixed-sample surrogates are built from a fixed set of completed model evaluations.
The user first runs a sampling study, such as a Halton study, Latin-hypercube
study, or parameter study, and then passes the resulting
:class:`matcal.core.study_base.StudyResults` object to
:class:`matcal.core.surrogates.SurrogateGenerator`.

Fixed-sample surrogates differ from adaptive surrogates in that all training
samples are selected and evaluated before surrogate construction begins. The
training samples are determined by the user's initial sampling design, such as
Latin hypercube sampling, Halton sequences, or uniform parameter grids. Once
the model evaluations are complete, the surrogate generator fits a predictive
model to the supplied training data. The surrogate generator does not choose
new sample points adaptively based on surrogate error or uncertainty. This
approach is straightforward when a training data set already exists or when
the sampling design is determined by external requirements.

Response Dimensionality Reduction with PCA
------------------------------------------

PCA Theory
^^^^^^^^^^

Many MatCal model responses are vectors rather than single scalar values. For
example, a model may return displacement at many spatial locations, temperature
over time, or force as a function of displacement. If the response vector has
many entries, directly training a separate surrogate for every response
component can be expensive and difficult.

MatCal uses principal component analysis (PCA) to reduce the dimension of large
response vectors.

Suppose a model is evaluated at :math:`n` different parameter points. At each
parameter point, the model returns a response vector with :math:`m` values. The
training responses can be arranged into a matrix

.. math::

   Y =
   \begin{bmatrix}
   y_{11} & y_{12} & \cdots & y_{1m} \\
   y_{21} & y_{22} & \cdots & y_{2m} \\
   \vdots & \vdots & \ddots & \vdots \\
   y_{n1} & y_{n2} & \cdots & y_{nm}
   \end{bmatrix}
   \in \mathbb{R}^{n \times m}.

Each row corresponds to one model evaluation. Each column corresponds to one
response location, time step, or other quantity of interest.

PCA represents this response matrix in a lower-dimensional basis. Conceptually,
the response at a parameter point is approximated as

.. math::

   y(x) \approx \bar{y}
   + a_1(x) \phi_1
   + a_2(x) \phi_2
   + \cdots
   + a_p(x) \phi_p,

where:

* :math:`\bar{y}` is the mean response;
* :math:`\phi_1, \phi_2, \ldots, \phi_p` are PCA basis vectors, also called
  modes or principal components;
* :math:`a_1(x), a_2(x), \ldots, a_p(x)` are scalar coefficients, also called
  PCA amplitudes or latent variables;
* :math:`p` is the number of retained PCA modes.

The important idea is that the surrogate does not need to predict every entry
of the full response vector directly. Instead, it predicts the smaller set of
PCA amplitudes

.. math::

   a(x) =
   \begin{bmatrix}
   a_1(x) & a_2(x) & \cdots & a_p(x)
   \end{bmatrix}.

After these amplitudes are predicted, the full response vector is reconstructed
using the PCA basis.

PCA is usually computed using a singular value decomposition. If the centered
and scaled response matrix is denoted by :math:`\tilde{Y}`, then

.. math::

   \tilde{Y} = U \Sigma V^T.

Here:

* :math:`U` contains left singular vectors;
* :math:`\Sigma` contains singular values;
* :math:`V` contains right singular vectors;
* the columns of :math:`V` define response-space basis directions.

The singular values indicate how much variation is captured by each mode.
Large singular values correspond to dominant response patterns. Small singular
values correspond to weaker patterns.

If only the first :math:`p` modes are retained, the approximation becomes

.. math::

   \tilde{Y} \approx U_p \Sigma_p V_p^T.

For users not familiar with this notation, the main interpretation is:

* PCA finds the dominant shapes or patterns in the response data.
* Each model response is approximated as a weighted combination of those
  dominant patterns.
* The surrogate predicts the weights instead of predicting the full response
  directly.

This is useful when the response vector is large but most of its variation can
be described by a small number of dominant patterns.

PCA Implementation Details
^^^^^^^^^^^^^^^^^^^^^^^^^^

In MatCal's implementation, PCA is used automatically only when the number of
quantities of interest, or response features, is greater than 15. If the
response has 15 or fewer features, MatCal skips PCA and uses the original data response
features directly. This avoids unnecessary decomposition for small responses.

The scikit-learn implementation of PCA is used by MatCal :cite:`scikit-learn`.

MatCal also scales parameters and responses internally before training. The
generated surrogate returns predictions in the original physical response space,
so users do not need to manually undo the scaling or PCA reconstruction.

SurrogateGenerator Implementation Details
-----------------------------------------

Fixed-sample surrogates are built with
:class:`matcal.core.surrogates.SurrogateGenerator`.

A typical workflow is:

#. Run a MatCal study to generate training data.
#. Create a :class:`~matcal.core.surrogates.SurrogateGenerator` from the study
   results.
#. Select the response fields to model with
   :meth:`~matcal.core.surrogates.SurrogateGenerator.set_fields_of_interest`.
#. Configure PCA behavior with
   :meth:`~matcal.core.surrogates.SurrogateGenerator.set_PCA_details`.
#. Generate and save the surrogate with
   :meth:`~matcal.core.surrogates.SurrogateGenerator.generate`.

The basic mathematical structure is

.. math::

   x \xrightarrow{\text{regressor}} \hat{a}(x)
   \xrightarrow{\text{PCA reconstruction}} \hat{y}(x),

where :math:`x` is the parameter vector, :math:`\hat{a}(x)` is the predicted
latent response vector, and :math:`\hat{y}(x)` is the final predicted physical
response.

If PCA is not used, the structure is simpler:

.. math::

   x \xrightarrow{\text{regressor}} \hat{y}(x).

The main configuration options are:

``surrogate_type``
    Controls how regressors are assigned to response components.

    ``"PCA Multiple Regressors"``
        Builds one regressor for each latent coordinate, or for each response
        component when PCA is not used. This is the default. In equation form,
        MatCal trains separate maps

        .. math::

           \hat{a}_j(x) = g_j(x),
           \qquad j = 1, \ldots, p.

        Each :math:`g_j` is a separate regression model. This can be flexible
        and accurate because each latent coordinate is learned independently.

    ``"PCA Monolithic Regressor"``
        Builds one multi-output regressor that predicts the full latent vector,
        or the full response vector when PCA is not used. In equation form,
        MatCal trains one map

        .. math::

           \hat{a}(x) = g(x).

        This can be more compact, but performance depends on the selected
        regressor and problem.

``regressor_type``
    Controls the machine-learning model used to map model parameters to latent
    response coordinates. Implemented options are:

    * ``"Gaussian Process"``
    * ``"RBF"``
    * ``"Random Forest"``

``interpolation_field`` and ``interpolation_locations``
    These options are used for curve-like responses. MatCal interpolates each
    training response onto a common set of independent-variable locations before
    training the surrogate. For scalar responses, users commonly provide a
    one-point independent-variable array.

``training_fraction``
    Controls how MatCal splits supplied data into training and test data. If
    ``training_fraction=1.0``, then separate ``test_eval_info`` must be provided
    so that the surrogate can still be scored on data not used for training.

``decomp_var``
    Controls how many PCA modes are retained when PCA is active. For example,
    ``decomp_var=0.99`` keeps enough PCA modes to explain 99% of the response
    variance. An integer value can also be supplied to request a fixed number of
    components. This option only affects fields for which PCA is actually used.
    MatCal skips PCA for fields with 15 or fewer response features.

The generated surrogate can be evaluated using positional parameters, keyword
parameters, a parameter dictionary, or a batch array. For batch arrays, use
``batch_evaluate=True``.

Gaussian Process Surrogates
---------------------------

Gaussian Process Theory
^^^^^^^^^^^^^^^^^^^^^^^

A Gaussian process (GP) surrogate treats the unknown model response as a random
function. Instead of assuming a fixed polynomial or neural-network form, a GP
defines a probability distribution over possible functions. The final prediction
is based on functions that are consistent with the observed training data.

The fixed-sample PCA/GP surrogate workflow used in MatCal follows the general
approach described in :cite:`pca_gp_surrogates`: high-dimensional response data
may first be reduced with PCA, then Gaussian-process regressors are trained to
predict the PCA amplitudes from the model parameters. The predicted amplitudes
are finally reconstructed into the original physical response space.

Suppose the training data are

.. math::

   X =
   \begin{bmatrix}
   x_1^T \\
   x_2^T \\
   \vdots \\
   x_n^T
   \end{bmatrix},
   \qquad
   y =
   \begin{bmatrix}
   y_1 \\
   y_2 \\
   \vdots \\
   y_n
   \end{bmatrix},

where :math:`x_i` is the parameter vector for training sample :math:`i`, and
:math:`y_i` is the corresponding scalar response or latent PCA coordinate.

A GP assumes that the responses are jointly Gaussian:

.. math::

   y \sim \mathcal{N}(m(X), K(X, X)).

Here:

* :math:`m(X)` is the mean function evaluated at the training points;
* :math:`K(X, X)` is a covariance matrix;
* the covariance matrix is built from a kernel function.

The kernel function defines how strongly two points are related. A common
kernel is the radial-basis-function kernel,

.. math::

   k(x, x')
   =
   \sigma_f^2
   \exp
   \left(
   -\frac{1}{2}
   \sum_{j=1}^{d}
   \frac{(x_j - x'_j)^2}{\ell_j^2}
   \right),

where:

* :math:`x` and :math:`x'` are two parameter points;
* :math:`d` is the number of parameters;
* :math:`\sigma_f^2` controls the overall response variance;
* :math:`\ell_j` is a length scale for parameter :math:`j`.

The length scale :math:`\ell_j` is important. If :math:`\ell_j` is large, the
response is assumed to change slowly in parameter direction :math:`j`. If
:math:`\ell_j` is small, the response is allowed to change rapidly in that
direction.

For a new point :math:`x_*`, the GP prediction has a mean and variance. A common
form for the predictive mean is

.. math::

   \hat{y}(x_*)
   =
   k_*^T
   \left(
   K + \sigma_n^2 I
   \right)^{-1}
   y,

where:

* :math:`K` is the covariance matrix between all training points;
* :math:`k_*` is the vector of covariances between the new point and each
  training point;
* :math:`\sigma_n^2 I` is a small noise or regularization term;
* :math:`I` is the identity matrix.

This equation says that the prediction is a weighted combination of the training
responses. The weights are determined by the kernel-based similarity between
the new point and the training data.

The GP predictive variance is commonly written as

.. math::

   \mathrm{Var}[\hat{y}(x_*)]
   =
   k(x_*, x_*)
   -
   k_*^T
   \left(
   K + \sigma_n^2 I
   \right)^{-1}
   k_*.

The variance is small near well-sampled regions and larger in regions far from
training data. This uncertainty estimate is one reason GP models are commonly
used in adaptive sampling.

Gaussian Process Implementation Details
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MatCal's Gaussian-process fixed-sample surrogates use
``sklearn.gaussian_process.GaussianProcessRegressor``.

If the user does not provide a kernel, MatCal uses a default kernel of the form

.. math::

   k(x, x')
   =
   C \, k_\mathrm{RBF}(x, x')

where:

* :math:`C` is a constant kernel and
* :math:`k_\mathrm{RBF}` is an RBF covariance kernel.

When the predicted response has more than 15 features, MatCal trains the GP
surrogate on PCA coordinates instead of directly on every response feature. For
15 or fewer features, the GP is trained directly on the scaled response
features.

Useful GP options include:

``n_restarts_optimizer``
    Number of times the kernel hyperparameter optimization is restarted.

``alpha``
    Additional diagonal regularization added to the covariance matrix.

``normalize_y``
    Whether scikit-learn normalizes the training targets before fitting.

``kernel``
    A user-specified scikit-learn kernel.

GPs are often accurate for smooth deterministic simulation data, but training can
become expensive for large training sets because standard GP training requires
operations on the dense covariance matrix.

Radial Basis Function Surrogates
--------------------------------

Radial Basis Function Theory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A radial basis function (RBF) surrogate approximates a response using functions
that depend on distance from training points. The basic scalar RBF interpolant
has the form

.. math::

   \hat{y}(x)
   =
   \sum_{i=1}^{n}
   w_i \, \varphi(\|x - x_i\|),

where:

* :math:`x` is the point where a prediction is needed;
* :math:`x_i` is training point :math:`i`;
* :math:`w_i` is a fitted weight;
* :math:`\varphi(r)` is a radial basis function;
* :math:`r = \|x - x_i\|` is the distance between :math:`x` and :math:`x_i`.

The word "radial" means the basis function depends only on distance, not on
direction. Points at the same distance from a training point have the same basis
function value.

Common radial basis functions include Gaussian, multiquadric, inverse
multiquadric, cubic, and thin-plate spline functions. For example, a Gaussian
RBF has the form

.. math::

   \varphi(r) = \exp\left(-(\epsilon r)^2\right),

where :math:`\epsilon` controls the width of the basis function.

The weights :math:`w_i` are chosen so that the surrogate matches or approximates
the training responses. In exact interpolation, the surrogate satisfies

.. math::

   \hat{y}(x_i) = y_i,
   \qquad i = 1, \ldots, n.

RBF surrogates are intuitive: the prediction at a new point is assembled from
distance-weighted influence functions centered at the known training points.
Nearby points generally influence the prediction more strongly than distant
points.

Radial Basis Function Implementation Details
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MatCal implements RBF fixed-sample surrogates with
``scipy.interpolate.RBFInterpolator`` through a scikit-learn-like wrapper.

The MatCal regressor type is:

.. code-block:: python

   regressor_type="RBF"

By default, MatCal uses a local RBF interpolator and limits the number of neighbors
included in the RBF to 20. This
means that each prediction uses a nearby subset of training samples rather than
all training samples. This can reduce prediction cost for large training sets.

Users can change this behavior by passing RBF keyword arguments through the
:class:`~matcal.core.surrogates.SurrogateGenerator`.

For example:

.. code-block:: python

   surrogate_generator = mc.SurrogateGenerator(
       study_results,
       regressor_type="RBF",
       neighbors=25,
   )

When the response has more than 15 features, MatCal applies PCA before training
the RBF model. For smaller responses, the RBF model predicts the scaled original-response-space
features directly.

Because the RBF implementation does not provide predictive standard deviations,
uncertainty-based metrics such as negative log predictive density are not
meaningful for RBF surrogates.

Random Forest Surrogates
------------------------

Random Forest Theory
^^^^^^^^^^^^^^^^^^^^

A random forest surrogate is an ensemble of decision trees. A single decision
tree partitions the parameter space into regions and assigns a simple prediction
to each region. For regression, the prediction in a terminal region, or leaf, is
often the average of the training responses in that leaf.

A single decision tree prediction can be written conceptually as

.. math::

   \hat{y}_\mathrm{tree}(x)
   =
   \sum_{\ell=1}^{L}
   c_\ell \, I(x \in R_\ell),

where:

* :math:`R_\ell` is leaf region :math:`\ell`;
* :math:`c_\ell` is the response value assigned to that leaf;
* :math:`I(x \in R_\ell)` is an indicator function that equals 1 if :math:`x`
  is in region :math:`R_\ell` and 0 otherwise;
* :math:`L` is the number of leaf regions.

A random forest averages many such trees:

.. math::

   \hat{y}(x)
   =
   \frac{1}{N_\mathrm{trees}}
   \sum_{b=1}^{N_\mathrm{trees}}
   \hat{y}_b(x),

where :math:`\hat{y}_b(x)` is the prediction from tree :math:`b`.

Each tree is trained on a randomized version of the data and often considers
random subsets of parameters when splitting nodes. This randomness causes the
trees to make different errors. Averaging many trees reduces variance and
usually improves robustness compared with a single tree.

For users unfamiliar with tree models, the practical interpretation is:

* each tree asks a sequence of yes/no questions about the input parameters;
* the final answer places the point into a region of parameter space;
* the tree predicts a response for that region;
* the forest prediction is the average of many tree predictions.

Random forests can be useful for nonlinear and irregular responses. However,
they are not smooth interpolants. Their predictions are often piecewise constant
or only weakly smooth, so they may not be ideal when a smooth response surface
is required.

Random Forest Implementation Details
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

MatCal's random forest fixed-sample surrogates use
``sklearn.ensemble.RandomForestRegressor``.

The MatCal regressor type is:

.. code-block:: python

   regressor_type="Random Forest"

Additional keyword arguments are passed directly to scikit-learn. For example:

.. code-block:: python

   surrogate_generator = mc.SurrogateGenerator(
       study_results,
       regressor_type="Random Forest",
       n_estimators=100,
       random_state=123,
   )

When the response has more than 15 features, MatCal applies PCA and trains the
random forest in the reduced latent space. For 15 or fewer response features,
the random forest predicts the scaled response features directly.

Random forests do not provide the same predictive standard deviation interface
as Gaussian-process regressors. Therefore, uncertainty-based diagnostics such as
negative log predictive density are not generally meaningful for this regressor
type.

Adaptive Surrogates
===================

Adaptive surrogate studies build a surrogate iteratively. Instead of requiring
the user to provide all training samples in advance, the adaptive study selects
new parameter points based on the current surrogate, model responses, and an
adaptive sampling strategy.

The adaptive surrogate workflow is useful when each model evaluation is
expensive and the user wants to concentrate samples in regions that are difficult
to approximate.

MatCal currently implements two adaptive surrogate strategies:

* Voronoi adaptive surrogate studies.
* Sparse-grid adaptive surrogate studies.

AdaptiveSurrogate Container
---------------------------

Both adaptive workflows store their results in an
:class:`matcal.core.adaptive_surrogates.AdaptiveSurrogate` object, or a subclass
of it.

The adaptive surrogate object stores:

* the retained surrogate models;
* the test parameter points used to score the surrogates;
* the test responses;
* RMSE history;
* maximum absolute error history;
* global :math:`R^2` score history;
* sample-count history;
* metadata records for each adaptive batch.

The RMSE is computed as

.. math::

   \mathrm{RMSE}
   =
   \sqrt{
   \frac{1}{N}
   \sum_{i=1}^{N}
   \left(
   y_i - \hat{y}_i
   \right)^2
   },

where :math:`y_i` is a reference test value, :math:`\hat{y}_i` is the surrogate
prediction, and :math:`N` is the total number of scalar comparisons.

The maximum absolute error is

.. math::

   E_\mathrm{max}
   =
   \max_i
   |y_i - \hat{y}_i|.

The global :math:`R^2` score is

.. math::

   R^2
   =
   1
   -
   \frac{
   \sum_i (y_i - \hat{y}_i)^2
   }{
   \sum_i (y_i - \bar{y})^2
   },

where :math:`\bar{y}` is the mean reference response. An :math:`R^2` value near
1 indicates excellent agreement. A value near 0 indicates that the surrogate is
not much better than predicting the mean response.

To avoid very large saved surrogate files, MatCal does not need to retain every
surrogate object generated during adaptive training. The retention behavior is
controlled with:

.. code-block:: python

   study.set_surrogate_storage_options(
       best_n_surrogates=1,
       save_every_n_batches=None,
       score_metric="max_error",
   )

Voronoi Adaptive Surrogates
---------------------------

Voronoi Adaptive Theory
^^^^^^^^^^^^^^^^^^^^^^^

Voronoi adaptive sampling divides the parameter space into cells around the
current training samples. MatCal's Voronoi adaptive surrogate capability is
based on the cross-validation and K-fold cross-validation Voronoi adaptive
sampling concepts described in :cite:`voronoi_adaptive_surrogates`.
A Voronoi cell associated with sample :math:`s_i` is

.. math::

   V_i
   =
   \left\{
   x :
   \|x - s_i\| \leq \|x - s_j\|,
   \quad
   \text{for all } j \neq i
   \right\}.

In words, :math:`V_i` is the region of parameter space closer to sample
:math:`s_i` than to any other sample. The Voronoi cells form a partition of the
parameter domain.

The adaptive sampling idea is:

#. Estimate which existing samples are associated with large surrogate error.
#. Select the Voronoi cell associated with one of those high-error samples.
#. Add a new sample in that cell, far from the existing sample.

The point "far from the existing sample" promotes exploration within the selected
cell. The high-error criterion promotes exploitation of difficult regions.

A simple leave-one-out cross-validation error for sample :math:`s_i` is

.. math::

   e_i^\mathrm{LOO}
   =
   \left|
   y(s_i) - \hat{y}_{S \setminus s_i}(s_i)
   \right|.

Here:

* :math:`S` is the full set of training samples;
* :math:`S \setminus s_i` means the training set with sample :math:`s_i`
  removed;
* :math:`\hat{y}_{S \setminus s_i}` is the surrogate trained without sample
  :math:`s_i`;
* :math:`e_i^\mathrm{LOO}` measures how poorly the surrogate predicts sample
  :math:`s_i` when that sample is not included in training.

If :math:`e_i^\mathrm{LOO}` is large, then sample :math:`s_i` is important for
the surrogate, and its surrounding region may need more samples.

Full leave-one-out cross validation can be expensive because it requires fitting
one surrogate for each training sample. The K-fold cross-validation Voronoi
method reduces this cost.

In K-fold cross validation, the training samples are divided into :math:`K`
groups, or folds. For fold :math:`k`, a surrogate is trained without that fold
and tested on the samples in that fold. A fold error can be written as

.. math::

   e_k^\mathrm{KF}
   =
   \sum_{s_j \in \mathrm{fold}\ k}
   \left|
   y(s_j)
   -
   \hat{y}_{S \setminus \mathrm{fold}\ k}(s_j)
   \right|.

This error measures the aggregate effect of removing an entire fold. The
highest-error folds are treated as regions of interest. Leave-one-out
cross-validation can then be performed only on samples in those selected folds,
rather than on all samples.

After a high-error sample is selected, the next point is chosen inside that
sample's Voronoi cell. Conceptually,

.. math::

   x_\mathrm{new}
   =
   \arg\max_{x \in V_i}
   \|x - s_i\|.

This means that the new point is the point in the selected Voronoi cell that is
farthest from the existing sample :math:`s_i`. This encourages the new sample to
add information that is different from what is already known.

Voronoi Adaptive Implementation Details
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Voronoi adaptive surrogates are implemented by
:class:`matcal.core.adaptive_surrogates.VoronoiAdaptiveSurrogateStudy`.

The internal surrogate model is built using
:class:`matcal.core.surrogates.SurrogateGenerator`. Therefore, the Voronoi
adaptive surrogate can use the same fixed-sample surrogate machinery described
above, including:

* Gaussian-process regressors;
* RBF regressors;
* random forest regressors;
* PCA response reduction for responses with more than 15 features.

The default and most common choice is a Gaussian-process regressor.

Important user-facing options include:

``set_number_of_initial_samples``
    Sets the number of initial samples before adaptive refinement begins.

``set_cross_validation_options``
    Configures the K-fold and leave-one-out cross-validation procedure.

    Useful options include:

    * ``kfold_splits``: number of K-fold splits;
    * ``kfold_regions_for_loo``: number of highest-error folds retained;
    * ``loo_seed_candidate_count``: number of leave-one-out candidates retained, or ``"skip_loo"``;
    * ``cv_metric``: response-space error metric;
    * ``batch_size``: number of new samples requested per adaptive batch.

``set_voronoi_sampling_options``
    Configures the Voronoi geometry and candidate reduction behavior.

    Useful options include:

    * ``voronoi_type="full"`` for a full Voronoi tessellation;
    * ``voronoi_type="local"`` for a local nearest-neighbor tessellation;
    * ``iterative_updates=True`` to update the tessellation after each new
      point in a batch.

``set_surrogate_options``
    Passes options to :class:`~matcal.core.surrogates.SurrogateGenerator` and
    the selected regressor.

For example:

.. code-block:: python

   study.set_surrogate_options(
       regressor_type="Gaussian Process",
       n_restarts_optimizer=10,
       alpha=1.0e-8,
       normalize_y=True,
       decomp_var=0.99,
   )

``set_convergence_criteria``
    Configures an optional stopping criterion based on the change in a selected
    metric between successive adaptive batches.

    For deterministic metrics, the convergence check uses the same
    original-response-space common-test metrics stored by the adaptive surrogate:

    * ``"rmse"``: root-mean-squared error on the stored test set;
    * ``"max_error"``: maximum absolute error on the stored test set;
    * ``"r2"`` or ``"score"``: global :math:`R^2` score on the stored test set.

    For example:

    .. code-block:: python

       study.set_convergence_criteria(
           eps=1.0e-12,
           convergence_metric="max_error",
       )

    The special ``"nlpd"`` convergence metric is different. It uses the
    Gaussian-process latent-space negative log predictive density stored by the
    internal :class:`~matcal.core.surrogates.SurrogateGenerator`. This option is
    only valid when ``regressor_type="Gaussian Process"``.

Cross-validation errors used to select Voronoi refinement regions are computed
in original data response space for deterministic metrics such as ``"rmse"``,
``"mae"``, ``"sum_abs"``, and ``"nrmse"``. The special ``"nlpd"`` option uses
Gaussian-process latent-space uncertainty diagnostics instead.

These cross-validation metrics control where new Voronoi samples are placed.
They are separate from ``set_convergence_criteria``, which controls when the
adaptive loop stops based on the change in a selected metric between successive
batches.

Supported ``cv_metric`` values include:

* ``"rmse"``;
* ``"mae"`` or ``"abs"``;
* ``"sum_abs"``;
* ``"nrmse"``;
* ``"nlpd"``: Gaussian-process latent-space negative log predictive density.
  This option requires ``regressor_type="Gaussian Process"`` because it depends
  on predictive standard deviations.

The ``"sum_abs"`` option is closest to the KFCV-Voronoi error expression used
in :cite:`voronoi_adaptive_surrogates`.

Voronoi Batch Sampling
^^^^^^^^^^^^^^^^^^^^^^

The Voronoi adaptive study can add more than one point per adaptive batch. A
naive batch approach can cluster new samples in neighboring high-error cells.
MatCal supports an iterative batch update strategy: after a new batch point is
chosen, the Voronoi tessellation can be updated before choosing the next point.

Conceptually, for a batch of size :math:`B`, MatCal repeats the following steps:

.. math::

   x_\mathrm{new}^{(b)}
   =
   \arg\max_{x \in V_{i_b}}
   \|x - s_{i_b}\|,
   \qquad b = 1, \ldots, B,

with the Voronoi cells updated after each selected point when
``iterative_updates=True``. This tends to spread new batch points more
effectively than selecting all points from the original tessellation.

Sparse-Grid Adaptive Surrogates
-------------------------------

Sparse-Grid Theory
^^^^^^^^^^^^^^^^^^

Sparse-grid adaptive surrogates approximate a response using a structured set of
basis functions over the parameter space. They are based on the idea that many
smooth multidimensional functions can be approximated accurately without using a
full tensor-product grid.

For one parameter, an interpolating approximation may be written as

.. math::

   \hat{f}(x)
   =
   \sum_{i=1}^{n}
   c_i \psi_i(x),

where :math:`\psi_i(x)` are basis functions and :math:`c_i` are coefficients.

For multiple parameters, a tensor-product basis function has the form

.. math::

   \Psi_{\boldsymbol{i}}(x)
   =
   \psi_{i_1}(x_1)
   \psi_{i_2}(x_2)
   \cdots
   \psi_{i_d}(x_d),

where:

* :math:`d` is the number of parameters;
* :math:`x = (x_1, x_2, \ldots, x_d)` is a parameter vector;
* :math:`\boldsymbol{i} = (i_1, i_2, \ldots, i_d)` is a multi-index.

A full tensor grid uses many combinations of basis functions in every
dimension. The number of points can grow rapidly with dimension. For example,
if :math:`n` points are used in each of :math:`d` dimensions, the full grid has

.. math::

   n^d

points. This exponential growth is often called the curse of dimensionality.

A sparse grid avoids using all tensor-product combinations. Instead, it selects
a smaller set of multi-indices that are expected to be most important. A generic
sparse-grid approximation can be written as

.. math::

   \hat{f}(x)
   =
   \sum_{\boldsymbol{i} \in \mathcal{I}}
   c_{\boldsymbol{i}}
   \Psi_{\boldsymbol{i}}(x),

where :math:`\mathcal{I}` is the selected sparse index set.

Adaptive sparse grids refine this index set incrementally. The algorithm
estimates which candidate basis functions or subspaces are likely to improve the
approximation most, then adds corresponding samples and basis terms.

MatCal ranks candidate subspaces with PyApprox's ``L2SurplusIndicator``: the
root-mean-square surplus, or the change in the surrogate, at the samples the
candidate would add. Indicators based on changes in the response variance were
also evaluated. They refined localized features later, and the validation error
on the Peaks verification example stalled between about 200 and 300 samples.

For users not familiar with sparse-grid notation, the main idea is:

* a full grid samples every combination of points in every direction;
* a sparse grid samples only the most useful combinations;
* adaptive sparse grids add resolution where the approximation appears to need
  it most.

Sparse grids are often effective for smooth functions. For discontinuous or
highly localized responses, local piecewise bases can be more stable than global
polynomial-like bases.

Sparse-Grid Implementation Details
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sparse-grid adaptive surrogates are implemented by
:class:`matcal.core.adaptive_surrogates.SparseGridAdaptiveSurrogateStudy`.

This workflow uses PyApprox's :cite:`pyapprox` adaptive sparse-grid functionality rather than
MatCal's PCA/GP surrogate machinery. Therefore, the sparse-grid surrogate does
not use the ``SurrogateGenerator`` PCA decomposition and does not use MatCal's
Gaussian-process, RBF, or random forest regressors.

The sparse-grid basis is configured with:

.. code-block:: python

   study.set_sparse_grid_basis(
       basis_type="piecewise",
       piecewise_degree=2,
   )

Available basis options are:

``"lagrange"``
    A global Lagrange basis using nested Clenshaw-Curtis-type points. This is
    often effective for smooth responses.

``"piecewise"``
    A local piecewise-polynomial basis. This can be more stable for nonsmooth
    responses than a global polynomial-like approximation. Supported polynomial
    degrees are 1, 2, and 3.

The adaptive sparse-grid limits are configured with:

.. code-block:: python

   study.set_sparse_grid_adaptivity_limits(
       max_level=20,
       pnorm=1.0,
   )

The sparse-grid study stores its adaptive history in a
:class:`matcal.core.adaptive_surrogates.SparseGridAdaptiveSurrogate`, which is a
subclass of :class:`~matcal.core.adaptive_surrogates.AdaptiveSurrogate`. This
wrapper converts MatCal-style parameter inputs into the orientation expected by
the sparse grid and packages sparse-grid predictions into the same field-based
format used by other MatCal surrogates.

With the default Lagrange basis, each retained sparse grid is stored as a
:class:`~matcal.core.portable_sparse_grid.PortableSparseGridFitResult`: the
same interpolant held in plain NumPy arrays. A saved surrogate therefore loads
and evaluates without PyApprox and keeps working when PyApprox changes. Its
``surrogate``, ``indices``, ``coefficients``, ``nsamples``, ``nsteps``,
``error`` and ``converged`` attributes match those of the PyApprox fit result.
Surrogates with the piecewise basis are still stored as PyApprox fit results,
so loading them needs a compatible PyApprox version; the study logs a warning
when it trains one.

Because sparse-grid surrogates are not built with
:class:`~matcal.core.surrogates.SurrogateGenerator`, the following fixed-sample
surrogate options do not apply:

* ``regressor_type``;
* Gaussian-process settings;
* RBF settings;
* random forest settings;
* PCA ``decomp_var``.

Sparse-grid evaluation performance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sparse grids with the Lagrange basis are evaluated by MatCal with NumPy
matrix products, so numba settings do not affect them.

PyApprox evaluates its own sparse grids during training and when evaluating
piecewise-basis surrogates. It uses parallel kernels compiled by
`numba <https://numba.pydata.org>`_ when numba is installed. Without numba,
PyApprox falls back to a much slower NumPy implementation, so install numba
when training sparse-grid surrogates.

A sparse-grid surrogate is evaluated one subspace at a time, and a large
surrogate can contain thousands of subspaces. Each subspace evaluation is a
small parallel task, so the cost of starting and synchronizing threads can
exceed the work itself. As a result, numba's defaults (the first available
threading layer, with one thread per core) can be several times slower than
a tuned setting. Two environment variables control this:

``NUMBA_THREADING_LAYER_PRIORITY``
    The order in which numba tries its threading layers. For sparse-grid
    evaluation, the OpenMP layer (``omp``) has performed best in MatCal
    testing; the ``workqueue`` layer was 3 to 15 times slower, and the ``tbb``
    layer slowed down as threads were added.

``NUMBA_NUM_THREADS``
    The number of threads numba uses. With the ``omp`` layer, performance was
    nearly flat from 4 to 16 threads in MatCal testing, so a moderate count
    such as 4 is a safe default. With the ``tbb`` and ``workqueue`` layers,
    adding threads made evaluation slower.

A good starting point is:

.. code-block:: bash

   export NUMBA_THREADING_LAYER_PRIORITY="omp tbb workqueue"
   export NUMBA_NUM_THREADS=4

These variables must be set before Python starts, because numba reads them
when it is first imported. Using a priority list rather than
``NUMBA_THREADING_LAYER=omp`` lets numba fall back to another layer on systems
without OpenMP instead of raising an error. The best thread count depends on
the machine and the surrogate, so time a representative evaluation with a few
settings when performance matters.

Choosing a Surrogate Workflow
=============================

Use a fixed-sample surrogate when:

* a training data set already exists;
* the desired sample locations are known in advance;
* the model is inexpensive enough to sample with a standard design;
* the goal is to build a reusable approximation from fixed data.

Use a Voronoi adaptive surrogate when:

* model evaluations are expensive;
* important response behavior is localized in the parameter space;
* the user wants MatCal to concentrate samples in high-error regions;
* a GP, RBF, or random forest response surrogate is desired.

Use a sparse-grid adaptive surrogate when:

* the response is smooth or moderately nonsmooth;
* a structured adaptive approximation is appropriate;
* PyApprox is available;
* the user wants an adaptive method that does not rely on Gaussian-process
  regression.

Surrogate Verification
======================

These examples verify several surrogate modeling workflows available in MatCal.
The examples use the two-dimensional Peaks benchmark function from the
KFCV-Voronoi adaptive sampling paper by :cite:`voronoi_adaptive_surrogates`.
This set of examples is meant to demonstrate features and behavior of the
surrogates in MatCal. They are not meant to be used as templates for user
MatCal files.

The Peaks function is a useful verification problem because most of the domain
is relatively smooth and low magnitude, while the important response behavior is
localized near a small region of the parameter space. This makes it a good test
for whether a sampling method can discover and refine important local features.

The verification examples include several surrogate workflows:

* fixed-sample Gaussian-process, RBF, and random-forest surrogates built from
  nested random samples;
* adaptive Voronoi Gaussian-process, RBF, and random-forest surrogates;
* an adaptive sparse-grid surrogate.

Each example reports validation RMSE, validation maximum absolute error, and an
empirical convergence rate. The convergence rate is estimated by fitting the
power law

.. math::

   E(N) \approx C N^{-p},

where ``E`` is the validation error, ``N`` is the number of training samples,
``C`` is a fitted constant, and ``p`` is the observed convergence rate. Larger
values of ``p`` indicate faster observed convergence.


.. include:: surrogate_verification/index.rst
   :start-after: :orphan:

Verification Results
--------------------

The following results were obtained for the Peaks verification examples. The
Peaks function is continuous and mostly smooth over the domain, with localized
high-gradient behavior that makes it useful for testing whether adaptive
sampling can discover and refine important local features.

.. list-table:: Peaks surrogate verification results
   :header-rows: 1
   :widths: 34 12 16 18 22 16 18

   * - Method
     - Final samples
     - Final RMSE
     - Final max error
     - Best max error, sample count
     - RMSE rate ``p``
     - Max-error rate ``p``
   * - Fixed-sample random-sampling GP
     - 150
     - 5.111100e-01
     - 4.808070e+00
     - 4.393954e+00 at 140
     - 0.7237
     - 0.3678
   * - Fixed-sample random-sampling RBF
     - 150
     - 5.606465e-01
     - 4.819553e+00
     - 4.819553e+00 at 150
     - 0.3639
     - 0.1775
   * - Fixed-sample random-sampling random forest
     - 150
     - 1.000573e+00
     - 7.446087e+00
     - 7.334305e+00 at 80
     - 0.1169
     - 0.0447
   * - Adaptive Voronoi GP
     - 150
     - 3.016666e-02
     - 1.588163e-01
     - 1.588163e-01 at 150
     - 1.9866
     - 2.2107
   * - Adaptive Voronoi RBF
     - 150
     - 7.177528e-02
     - 4.102925e-01
     - 3.519908e-01 at 123
     - 1.4752
     - 1.7587
   * - Adaptive Voronoi random forest
     - 150
     - 5.086865e-01
     - 3.297064e+00
     - 3.170707e+00 at 144
     - 0.2570
     - 0.3117
   * - Adaptive sparse grid
     - 769
     - 5.580570e-02
     - 3.334068e-01
     - 3.334068e-01 at 769
     - 0.6893
     - 0.6184

For all three surrogate-regressor families tested with random and adaptive
sampling, the adaptive sampling methods produced lower final validation errors
than the corresponding fixed-sample random-sampling examples. The adaptive
methods also outperformed all of the random-sampling examples in final maximum
absolute error. This is expected for the Peaks benchmark because the most
important approximation difficulty is localized, and adaptive methods can use
response information to place new samples in high-error regions.

Discussion
----------

The fixed-sample random-sampling examples provide a baseline for comparing the
adaptive methods. They have no knowledge of where the Peaks function
changes rapidly or where the most important local features are. As a result,
many samples may be spent in regions that are easy to approximate, while the
localized high-gradient region remains under-resolved.

Among the fixed-sample random-sampling cases, the Gaussian-process and RBF
surrogates produced similar final maximum errors, with the Gaussian-process
surrogate giving a somewhat lower final RMSE and faster observed convergence
rate. The fixed-sample random-forest surrogate performed worst for this smooth
two-dimensional interpolation problem. This behavior is consistent with the fact
that random forests are not smooth interpolants; their predictions are assembled
from decision-tree ensembles and can be less effective for representing smooth
localized features than Gaussian-process or RBF surrogates.

The adaptive Voronoi methods performed substantially better than the
fixed-sample random-sampling methods at the same final sample count of 150. The
KFCV-Voronoi adaptive sampling method uses cross-validation error to identify
regions where the surrogate is performing poorly, then uses Voronoi cell
geometry to place new samples away from existing samples in those important
regions. Because the Peaks function has localized difficult behavior, this
sampling strategy can concentrate samples where they are most valuable.
The adaptive Voronoi Gaussian-process surrogate gave the best overall result in
this verification set. The adaptive Voronoi RBF surrogate also performed well. 

The adaptive Voronoi random-forest surrogate also improved substantially over
the fixed-sample random-sampling random-forest surrogate. 
Its errors are much lower than the corresponding fixed-sample random-forest
errors. However, the adaptive Voronoi random-forest surrogate did not match the
accuracy of the adaptive Voronoi Gaussian-process or RBF surrogates. This is
consistent with the expected behavior of random forests on a smooth
interpolation benchmark.

The adaptive sparse-grid surrogate also performed substantially better than the
random-sampling baselines. Sparse grids use a structured approximation space and
adaptive refinement, so they are more systematic than purely random sampling.
However, sparse-grid methods are still constrained by their grid-based
structure. They tend to perform best when the response is globally smooth or
when important features can be efficiently represented by the sparse-grid basis.
The Peaks function has a localized region of strong response variation, so the
sparse grid must spend samples refining a structured grid representation of a
local feature. Its best prediction errors were much lower than the fixed-sample
random-sampling errors, but the sparse-grid run required more samples than the
adaptive Voronoi runs. This is expected for this type of localized feature: the
Voronoi adaptive sampling methods can place samples directly in high-error
regions, while the sparse-grid method refines a structured approximation.

Overall, the results demonstrate the expected benefit of adaptive sampling for
this benchmark. All adaptive sampling methods performed better than all
fixed-sample random-sampling examples in final maximum absolute error. The
adaptive Voronoi Gaussian-process and RBF surrogates were especially effective
because they combined smooth surrogate models with sample placement targeted at
localized high-error regions.

These results should not be interpreted as a universal ranking of surrogate
methods. The best surrogate and sampling strategy are highly dependent on the
function being approximated. A sparse-grid surrogate may be very effective for a
smooth response with distributed global variation. A random or space-filling
fixed-sample design may be adequate when the response is simple or when adaptive
sampling is not possible. Voronoi adaptive sampling is particularly attractive
when important response features are localized and expensive model evaluations
should be concentrated in high-error regions. 

In general, users should select a surrogate workflow based on:

* expected smoothness of the response;
* whether important behavior is localized or distributed;
* number of input parameters;
* cost of each model evaluation;
* whether adaptive sampling is practical;
* desired accuracy metric, such as RMSE or maximum absolute error.

Sometimes, the answers to these questions are unknown, so it may be
useful to start with a random sampling method. If the behavior of interest
is not well predicted with the surrogates, it may be beneficial to
change to adaptive surrogates. Adaptive Voronoi surrogates
are useful for low-dimensional problems, roughly five input parameters or fewer,
and sparse-grid surrogates can perform well for problems with on the order
of 12 inputs.

Surrogate Studies
=================

These are user-facing examples for building surrogate models with MatCal.
They are intended to be copied, modified, and used as templates for users'
own studies. Each example is self-contained and shows the complete workflow
from defining parameters and a high-fidelity model through training, testing,
and interrogating a surrogate.

Example problem
---------------

The examples use a simple 2D thermal boundary-value problem motivated by a
foam/metal layered component exposed to a high-temperature environment. A foam
layer separates two steel layers. The top steel layer is heated by a far-field
radiative source and by convection from hot surrounding gas.
The steel layers are 1 cm thick and the foam layer is 1.5 cms thick. 
They are all 2.5 cms wide. The uncertain model
inputs are:

* convective heat-transfer coefficient, ``H``;
* far-field source temperature, ``T_inf``; and
* surrounding air temperature, ``T_air``.

The surrogate models predict thermocouple temperature histories in the layered
component. The ``TC_top`` thermocouple is at the junction between the 
foam and steel near the top and the ``TC_bottom`` thermocouple 
is at the lower foam/steel junction. 
The examples use a common deterministic Halton test set so that the
standard and adaptive surrogate approaches can be compared quantitatively.

A schematic of the boundary value problem is shown below.

.. figure:: figures/thermal_example_boundary_value_problem.png
   :scale: 40%
   :align: center

   Schematic of the layered material boundary value problem. 


.. include:: surrogate_examples/index.rst
   :start-after: :orphan:

Common-test results
-------------------
The examples were evaluated using a common deterministic Halton test set with
250 test samples to allow for a meaningful quantitative comparison among
the different surrogate methods. The standard LHS surrogate predicts both ``TC_top`` and
``TC_bottom``. The adaptive examples were configured as single-response
surrogates for ``TC_bottom`` only, so no corresponding adaptive ``TC_top``
results are available from these runs.

The table below reports the available common-test metrics. The ``TC_bottom`` row
for the standard LHS surrogate is included because the corresponding ``TC_top``
result is also available. The adaptive rows are reported for their configured
single target response, ``TC_bottom``.

.. list-table:: Common-test surrogate verification results
   :header-rows: 1
   :widths: 34 12 14 14 16 18 14

   * - Method
     - Field
     - Best iteration
     - Training samples
     - RMSE
     - Max absolute error
     - R2
   * - Standard LHS GP
     - TC_bottom
     - --
     - 500
     - 2.496285e+00
     - 3.021072e+01
     - 0.999693
   * - Adaptive Voronoi GP
     - TC_bottom
     - 6
     - 118
     - 1.425428e+00
     - 1.423049e+01
     - 0.999900
   * - Adaptive Voronoi RBF
     - TC_bottom
     - 18
     - 154
     - 2.205570e+00
     - 1.315047e+01
     - 0.999761
   * - Adaptive sparse grid
     - TC_bottom
     - 21
     - 233
     - 4.383081e-01
     - 2.574094e+00
     - 0.999991

Results discussion
------------------

The common-test results show that all surrogate approaches produced high global
``R2`` values, but the maximum absolute error provides a more discriminating
measure of performance for this transient thermal response. This is important
because a surrogate can have an excellent global ``R2`` while still producing
localized errors that may matter for engineering use.

The standard LHS Gaussian-process surrogate provides the baseline. It was trained
with 500 Latin-hypercube samples and predicts both thermocouple responses. On
the common test set, the ``TC_top`` response had a lower RMSE and lower maximum
absolute error than ``TC_bottom``. The ``TC_bottom`` response was more difficult
for the standard surrogate, with a maximum absolute error of about 30 K. This is
consistent with the example motivation for choosing ``TC_bottom`` as the target
field in the adaptive surrogate studies.

The adaptive Voronoi Gaussian-process surrogate improved the ``TC_bottom``
prediction while using substantially fewer training samples than the standard
LHS surrogate. Its best retained surrogate used 118 training samples and reduced
the ``TC_bottom`` RMSE from about 2.50 K for the standard LHS surrogate to about
1.43 K. It also reduced the maximum absolute error from about 30.2 K to about
14.2 K. This demonstrates the benefit of using response information to place new
training samples in regions where the surrogate error is high.

The adaptive Voronoi RBF surrogate also improved the ``TC_bottom`` maximum
absolute error relative to the standard LHS surrogate. Its best retained
surrogate used 154 training samples and produced a maximum absolute error of
about 13.2 K, slightly lower than the adaptive Voronoi GP result. Its RMSE,
however, was higher than the adaptive Voronoi GP RMSE. This indicates that the
RBF surrogate reduced the worst localized error somewhat better in this run, but
the GP surrogate gave a better average error over the full common test set.

The adaptive sparse-grid surrogate gave the best ``TC_bottom`` result in this
verification set. Its best retained surrogate used 233 training samples and
achieved an RMSE of about 0.44 K and a maximum absolute error of about 2.57 K.
This was the only reported method to reduce the common-test maximum absolute
error below the 3 K target used in the adaptive examples. For this problem, the
sparse-grid approximation appears to be very effective for the smooth thermal
response over the three-dimensional parameter space.

These results should not be interpreted as a universal ranking of surrogate
methods. The best method depends on the response smoothness, dimensionality,
available training budget, and the error metric of interest. For this example:

* the standard LHS surrogate is straightforward and predicts both thermocouple
  responses, but required 500 training samples and had the largest
  ``TC_bottom`` maximum error;
* the adaptive Voronoi GP surrogate gave a strong reduction in ``TC_bottom``
  error with the fewest adaptive training samples;
* the adaptive Voronoi RBF surrogate gave the lowest maximum error among the
  Voronoi runs, but not the lowest RMSE;
* the adaptive sparse-grid surrogate gave the best overall ``TC_bottom`` error
  metrics, but required more training samples than the Voronoi adaptive GP and
  RBF runs.

The adaptive examples train one target response at a time. Therefore, a direct
method-by-method comparison of both ``TC_top`` and ``TC_bottom`` would require
running separate adaptive studies for ``TC_top`` using the same settings and
common test set. The current results are best interpreted as a comparison between
a two-output standard LHS surrogate and several single-output adaptive
surrogates targeted at the more difficult ``TC_bottom`` response.


Template usage
--------------

To use these examples as templates for a new study:

#. Replace the ``Parameter`` definitions with the uncertain inputs for the new
   model.
#. Replace the SIERRA/Aria model definition with the user's high-fidelity model.
#. Update the independent variable and prediction locations, such as time,
   displacement, or spatial position.
#. Update the target response fields, such as temperature, force, stress, or
   displacement.
#. Choose a surrogate training strategy:
   
   * standard LHS sampling for a straightforward baseline;
   * Voronoi adaptive sampling for response-driven point placement;
   * sparse-grid adaptivity for smooth responses; or
   * Voronoi adaptive sampling with an RBF backend for deterministic local
     interpolation.

#. Keep the common-test-set pattern if comparing multiple surrogate approaches.
   The test set should be independent of the validation points used for plotting
   example error curves.

.. include:: pretrained_surrogates_includes.rst
