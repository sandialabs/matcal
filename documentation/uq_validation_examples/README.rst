Template Examples
-----------------
Each example is a single file that can be copied as the starting point of a
new study. The models are inexpensive Python implementations of uniaxial
Voce hardening, and the data are synthetic, so the examples run quickly and
the true answers are known. In practice, replace them with your model and
your data import.

``plot_a_embedded_laplace_validation_template.py``
    Quantifies specimen-to-specimen variability from repeat tension tests
    with :class:`~matcal.core.parameter_studies.LaplaceStudy`. It then
    validates the push-forward predictions against new specimens loaded to
    twice the calibration strain.

``plot_b_bayesian_calibration_validation_template.py``
    Calibrates one specimen with
    :func:`~matcal.dakota.uncertainty_quantification_studies.DramBayesianCalibrationStudy`
    using data that stop before the hardening saturates. It then checks the
    posterior predictive interval against the rest of that specimen's test.
