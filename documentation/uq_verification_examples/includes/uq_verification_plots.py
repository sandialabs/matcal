"""
Metrics, tables and plots for the uncertainty quantification verification
examples.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.stats import wasserstein_distance

from includes.uq_verification_common import (
    PARAMETER_NAMES,
    GaussianPosterior,
    GridPosterior,
)

GAUSSIAN_SAMPLE_COUNT = 200000
CHAIN_PLOT_SAMPLE_COUNT = 2000
METHOD_COLORS = {"queso": "tab:orange", "muq": "tab:green"}
GAUSSIAN_COLORS = ("tab:blue", "tab:red", "tab:purple")


def sample_statistics(samples: np.ndarray) -> tuple:
    """Return the mean and population covariance of samples."""
    return np.mean(samples, axis=0), np.cov(samples, rowvar=False, ddof=0)


def compare_to_reference(
    name: str, samples: np.ndarray, reference: GridPosterior
) -> dict:
    """Compare posterior samples to the grid reference posterior.

    :return: a table row with the relative mean error, the relative
        Frobenius covariance error and the Wasserstein-1 distance of each
        marginal normalized by the reference standard deviation.
    """
    mean, covariance = sample_statistics(samples)
    reference_deviation = np.sqrt(np.diag(reference.covariance))
    row = {
        "method": name,
        "mean error": np.linalg.norm(mean - reference.mean)
        / np.linalg.norm(reference.mean),
        "covariance error": np.linalg.norm(covariance - reference.covariance)
        / np.linalg.norm(reference.covariance),
    }
    for index, parameter in enumerate(PARAMETER_NAMES):
        values, weights = reference.marginal(index)
        distance = wasserstein_distance(samples[:, index], values, v_weights=weights)
        row[f"W1({parameter})/sd"] = distance / reference_deviation[index]
    return row


def compare_methods(
    gaussians: dict, chains: dict, reference: GridPosterior, seed: int = 1
) -> list:
    """Build comparison rows for Gaussian approximations and MCMC chains."""
    rows = [
        compare_to_reference(
            name, gaussian.sample(GAUSSIAN_SAMPLE_COUNT, seed), reference
        )
        for name, gaussian in gaussians.items()
    ]
    rows += [
        compare_to_reference(f"{name} DRAM", chain, reference)
        for name, chain in chains.items()
    ]
    return rows


def print_table(rows: list) -> None:
    """Print comparison rows as a fixed-width table."""
    headers = list(rows[0].keys())
    print("  ".join(f"{header:>18s}" for header in headers))
    for row in rows:
        cells = [f"{row[headers[0]]:>18s}"] + [
            f"{row[key]:18.4e}" for key in headers[1:]
        ]
        print("  ".join(cells))


def effective_sample_size(values: np.ndarray) -> float:
    """Estimate the effective sample size of a chain of one parameter.

    The integrated autocorrelation time is summed with Geyer's initial
    positive sequence: autocorrelations are added in consecutive pairs
    until a pair sum is no longer positive.
    """
    deviations = np.asarray(values) - np.mean(values)
    number_of_samples = len(deviations)
    spectrum = np.fft.rfft(deviations, 2 * number_of_samples)
    autocovariance = np.fft.irfft(spectrum * np.conj(spectrum))[:number_of_samples]
    autocorrelation = autocovariance / autocovariance[0]
    paired = number_of_samples // 2 * 2
    pair_sums = autocorrelation[0:paired:2] + autocorrelation[1:paired:2]
    non_positive = np.flatnonzero(pair_sums <= 0.0)
    number_of_pairs = non_positive[0] if len(non_positive) else len(pair_sums)
    autocorrelation_time = -1.0 + 2.0 * np.sum(pair_sums[:number_of_pairs])
    return number_of_samples / max(autocorrelation_time, 1.0)


def print_sampling_table(dram_runs: dict) -> None:
    """Print the samples, model evaluations and effective sample sizes."""
    headers = ["library", "samples", "burn-in", "retained", "evaluations"]
    headers += [f"ESS({name})" for name in PARAMETER_NAMES]
    headers += ["evaluations/ESS"]
    print("  ".join(f"{header:>15s}" for header in headers))
    for library, run in dram_runs.items():
        sizes = [effective_sample_size(column) for column in run.chain.T]
        cells = [
            library,
            run.number_of_samples,
            run.number_of_burn_in_samples,
            len(run.chain),
            run.number_of_evaluations,
        ]
        cells += [f"{size:.0f}" for size in sizes]
        cells += [f"{run.number_of_evaluations / min(sizes):.1f}"]
        print("  ".join(f"{cell!s:>15s}" for cell in cells))


def fraction_outside_bounds(samples: np.ndarray, bounds: dict) -> float:
    """Return the fraction of samples outside the parameter bounds."""
    lower = np.array([bounds[name][0] for name in PARAMETER_NAMES])
    upper = np.array([bounds[name][1] for name in PARAMETER_NAMES])
    return float(np.mean(np.any((samples < lower) | (samples > upper), axis=1)))


def _add_covariance_ellipses(
    axis, gaussian: GaussianPosterior, label: str, color: str
) -> None:
    eigenvalues, eigenvectors = np.linalg.eigh(gaussian.covariance)
    angle = np.degrees(np.arctan2(eigenvectors[1, -1], eigenvectors[0, -1]))
    for scale, style in ((1.0, "-"), (2.0, "--")):
        width, height = 2.0 * scale * np.sqrt(eigenvalues[::-1])
        axis.add_patch(
            Ellipse(
                gaussian.mean,
                width,
                height,
                angle=angle,
                fill=False,
                color=color,
                linestyle=style,
                linewidth=1.5,
                label=label if scale == 1.0 else None,
            )
        )


def plot_joint_posterior(
    reference: GridPosterior, gaussians: dict, chains: dict, truth: dict, limits=None
) -> None:
    """Plot the reference posterior with Gaussian ellipses and chain samples.

    The black contours enclose 50 %, 90 % and 99 % of the reference
    posterior. Solid and dashed ellipses are the one and two standard
    deviation contours of each Gaussian approximation, which enclose about
    39 % and 86 % of its probability.
    """
    figure, axis = plt.subplots(figsize=(6, 5))
    contours = axis.contour(
        reference.a_values,
        reference.b_values,
        reference.probability.T,
        levels=credible_region_levels(reference.probability),
        colors="black",
        linewidths=1.0,
    )
    axis.clabel(contours, fmt=dict(zip(contours.levels, ("99%", "90%", "50%"))))
    for name, chain in chains.items():
        color = METHOD_COLORS.get(name, "tab:gray")
        thinned = chain[:: max(1, len(chain) // CHAIN_PLOT_SAMPLE_COUNT)]
        axis.scatter(
            thinned[:, 0],
            thinned[:, 1],
            s=2,
            alpha=0.4,
            color=color,
            label=f"{name} DRAM",
        )
    for (name, gaussian), color in zip(gaussians.items(), GAUSSIAN_COLORS):
        _add_covariance_ellipses(axis, gaussian, name, color)
    axis.plot(truth["a"], truth["b"], "k*", markersize=10, label="truth")
    _set_limits(axis, reference, limits)
    axis.set_xlabel("a")
    axis.set_ylabel("b")
    axis.legend(loc="upper right")
    figure.tight_layout()


def credible_region_levels(probability: np.ndarray, masses=(0.99, 0.9, 0.5)) -> list:
    """Return the probability levels enclosing the given posterior masses.

    The levels are increasing, so the first encloses the largest mass.
    """
    sorted_probability = np.sort(probability.ravel())[::-1]
    cumulative = np.cumsum(sorted_probability)
    return [sorted_probability[np.searchsorted(cumulative, mass)] for mass in masses]


def _set_limits(axis, reference: GridPosterior, limits) -> None:
    if limits is None:
        deviation = np.sqrt(np.diag(reference.covariance))
        grid_ranges = (reference.a_values, reference.b_values)
        limits = [
            (max(m - 4 * s, values[0]), min(m + 4 * s, values[-1]))
            for m, s, values in zip(reference.mean, deviation, grid_ranges)
        ]
    axis.set_xlim(*limits[0])
    axis.set_ylim(*limits[1])


def plot_marginals(reference: GridPosterior, gaussians: dict, chains: dict) -> None:
    """Plot each parameter's marginal for the reference and every method."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for index, axis in enumerate(axes):
        values, probability = reference.marginal(index)
        spacing = values[1] - values[0]
        axis.plot(
            values, probability / spacing, "k-", linewidth=2, label="grid reference"
        )
        for (name, gaussian), color in zip(gaussians.items(), GAUSSIAN_COLORS):
            deviation = np.sqrt(gaussian.covariance[index, index])
            density = np.exp(-0.5 * ((values - gaussian.mean[index]) / deviation) ** 2)
            axis.plot(
                values,
                density / (deviation * np.sqrt(2 * np.pi)),
                color=color,
                label=name,
            )
        for name, chain in chains.items():
            color = METHOD_COLORS.get(name, "tab:gray")
            axis.hist(
                chain[:, index],
                bins=60,
                density=True,
                histtype="step",
                color=color,
                label=f"{name} DRAM",
            )
        _set_marginal_limits(axis, reference, index)
        axis.set_xlabel(PARAMETER_NAMES[index])
        axis.set_ylabel("probability density")
    axes[0].legend()
    figure.tight_layout()


def _set_marginal_limits(axis, reference: GridPosterior, index: int) -> None:
    values, _ = reference.marginal(index)
    deviation = np.sqrt(reference.covariance[index, index])
    mean = reference.mean[index]
    axis.set_xlim(
        max(mean - 4 * deviation, values[0]), min(mean + 5 * deviation, values[-1])
    )


def plot_push_forward(
    model_function, data, gaussian: GaussianPosterior, seed: int = 3
) -> float:
    """Plot the repeat data with the 95 % push-forward band of a Gaussian.

    :return: the fraction of the data points inside the band.
    """
    samples = gaussian.sample(500, seed)
    predictions = np.array([model_function(a, b)["y"] for a, b in samples])
    x_values = model_function(*gaussian.mean)["x"]
    figure, axis = plt.subplots(figsize=(6, 4))
    for data_set in data["matcal_default_state"]:
        axis.plot(data_set["x"], data_set["y"], color="0.6", linewidth=0.8)
    lower, upper = np.percentile(predictions, [2.5, 97.5], axis=0)
    axis.fill_between(
        x_values,
        lower,
        upper,
        color="tab:blue",
        alpha=0.3,
        label="95% push-forward band",
    )
    axis.plot(
        x_values, np.mean(predictions, axis=0), "tab:blue", label="push-forward mean"
    )
    axis.set_xlabel("x")
    axis.set_ylabel("y")
    axis.legend()
    figure.tight_layout()
    inside = [
        (data_set["y"] >= np.interp(data_set["x"], x_values, lower))
        & (data_set["y"] <= np.interp(data_set["x"], x_values, upper))
        for data_set in data["matcal_default_state"]
    ]
    return float(np.mean(np.concatenate(inside)))
