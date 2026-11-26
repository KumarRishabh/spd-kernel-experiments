"""Validate paired trials and draw the median regret curves for Figure 3."""

from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

from ..figure_style import COLORS, PAPER_RC, current_work
from ..run_io import read_json, sha256_file, write_json
from .benchmarks import EmbeddedBenchmark, make_low_dimensional_benchmarks
from .inputs import (
    AMBIENT_DIMENSION, DIMENSIONS, INITIAL_POINTS, METHODS, OBJECTIVES,
    PAPER_EVALUATIONS, PAPER_TRIALS, SPECTRAL_METHOD, condition_name,
)

OBJECTIVE_NAMES = {
    "spectral_ackley": "Ackley",
    "rosenbrock_shifted": "Rosenbrock (shifted)",
    "styblinski_tang": "Styblinski-Tang",
}
STYLES = {
    "beta_prime": ("Stein", "stein", "-", "o", 4),
    "heat_matern": (current_work("Complex Matérn/heat"), "heat", "-", None, 0),
    "cauchy": (current_work("Gamma"), "cauchy", "-", None, 0),
    "random": ("Random search", "random", ":", None, 0),
    "log_euclidean": ("Log-Euclidean", "log_euclidean", "-.", "s", 2),
    "borovitskiy_matern": ("Riemannian Matérn", "matern", "--", "D", 6),
    SPECTRAL_METHOD: ("Ordered log-spectrum", SPECTRAL_METHOD, "-", "^", 5),
}
CURVE_COLORS = {**COLORS, SPECTRAL_METHOD: "#008A63"}
STATISTICS = ("median", "q25", "q75", "median_ci95_lower", "median_ci95_upper")
BOOTSTRAP_SEED = 731
BOOTSTRAP_REPLICATES = 10_000


def validate_regret(values, optimum):
    """Compute the incumbent at budget zero and after each additional evaluation."""
    regret = np.minimum.accumulate(values, axis=-1)[..., INITIAL_POINTS - 1:] - optimum
    if not np.isfinite(regret).all() or np.any(regret < 0):
        raise ValueError("Nonfinite or negative BO regret")
    return regret


def summarize(regrets):
    """Resample the same full trial IDs across methods in each condition."""
    rows = []
    for index, condition in enumerate(sorted({key[0] for key in regrets})):
        trial_counts = {regrets[condition, method].shape[0] for method in METHODS}
        if len(trial_counts) != 1:
            raise ValueError("Unequal paired BO trial counts")
        trials = trial_counts.pop()
        rng = np.random.default_rng(np.random.SeedSequence([BOOTSTRAP_SEED, index]))
        draws = rng.integers(0, trials, size=(BOOTSTRAP_REPLICATES, trials))
        for method in METHODS:
            values = regrets[condition, method]
            q25, median, q75 = np.quantile(values, [.25, .5, .75], axis=0)
            medians = np.concatenate([
                np.median(values[batch], axis=1) for batch in np.array_split(draws, 10)
            ])
            low, high = np.quantile(medians, [.025, .975], axis=0)
            rows.extend(
                dict(condition=condition, method=method, budget=budget,
                     median=center, q25=q_lo, q75=q_hi,
                     median_ci95_lower=ci_lo, median_ci95_upper=ci_hi)
                for budget, (center, q_lo, q_hi, ci_lo, ci_hi)
                in enumerate(zip(median, q25, q75, low, high))
            )
    return rows


def load_reference(reference: Path):
    record = read_json(reference / "provenance.json")
    for filename, expected in record["bundled_sha256"].items():
        if sha256_file(reference / filename) != expected:
            raise ValueError(f"BO reference hash differs for {filename}")

    regrets, counts = {}, 0
    with (np.load(reference / "objective_values.npz", allow_pickle=False) as targets,
          np.load(reference / "latent_points.npz", allow_pickle=False) as latent,
          np.load(reference / "ordered_log_spectrum.npz", allow_pickle=False) as spectrum):
        for dimension in DIMENSIONS:
            benchmarks = make_low_dimensional_benchmarks(dimension)
            for objective in OBJECTIVES:
                condition = condition_name(dimension, objective)
                benchmark = benchmarks[objective]
                optimum = record["reference_optimum"][condition]
                np.testing.assert_allclose(benchmark.optimum_value, optimum, rtol=1e-13, atol=1e-13)
                first = condition + "__" + METHODS[0]
                for method in METHODS:
                    key = condition + "__" + method
                    if method == SPECTRAL_METHOD:
                        values, points = spectrum[key + "__values"], spectrum[key + "__points"]
                    else:
                        values, points = targets[key], latent[key]
                    expected_shape = (PAPER_TRIALS, INITIAL_POINTS + PAPER_EVALUATIONS)
                    if values.shape != expected_shape or points.shape != (*expected_shape, dimension, dimension):
                        raise ValueError(f"Unexpected BO archive shape for {key}")
                    np.testing.assert_array_equal(points[:, :INITIAL_POINTS], latent[first][:, :INITIAL_POINTS])
                    np.testing.assert_array_equal(values[:, :INITIAL_POINTS], targets[first][:, :INITIAL_POINTS])
                    computed = np.array([[benchmark(point) for point in trial] for trial in points])
                    np.testing.assert_allclose(computed, values, rtol=1e-11, atol=1e-9, err_msg=key)
                    counts += values.size
                    regrets[condition, method] = validate_regret(values, optimum)
    rows = summarize(regrets)
    with (reference / "reference_plot_values.csv").open(newline="") as stream:
        expected = {
            (row["condition"], row["method"], int(row["budget"])):
                [float(row[field]) for field in STATISTICS]
            for row in csv.DictReader(stream)
        }
    for row in rows:
        if row["method"] == SPECTRAL_METHOD:
            continue
        key = (row["condition"], row["method"], row["budget"])
        np.testing.assert_allclose([row[field] for field in STATISTICS],
                                   expected.pop(key), rtol=1e-12, atol=1e-12, err_msg=str(key))
    if expected:
        raise ValueError("Extra BO archive curve points")

    return rows, counts, record


def load_fresh(output: Path, config, trials):
    regrets = defaultdict(list)
    paired = {}
    objectives_checked = 0
    expected_count = INITIAL_POINTS + config["evaluations"]
    dimension_objective = {
        condition_name(dimension, objective): (dimension, objective)
        for dimension in DIMENSIONS for objective in OBJECTIVES
    }
    for trial in trials:
        condition, method, index = trial["condition"], trial["method"], trial["trial"]
        dimension, objective = dimension_objective[condition]
        path = output / "runs" / condition / f"trial_{index:03d}" / method / "observations.npz"
        with np.load(path, allow_pickle=False) as saved:
            observations, values, projection = (saved[k] for k in ("observations", "values", "projection"))
        if (observations.shape != (expected_count, AMBIENT_DIMENSION, AMBIENT_DIMENSION)
                or values.shape != (expected_count,)
                or projection.shape != (AMBIENT_DIMENSION, dimension)):
            raise ValueError(f"Incomplete BO trial at {path}")
        benchmark = make_low_dimensional_benchmarks(dimension)[objective]
        embedded = EmbeddedBenchmark(benchmark, projection)
        computed = np.array([embedded(point) for point in observations])
        np.testing.assert_allclose(computed, values, rtol=1e-11, atol=1e-9, err_msg=str(path))
        payload = observations[:INITIAL_POINTS], values[:INITIAL_POINTS], projection
        anchor = paired.setdefault((condition, index), payload)
        for actual, first in zip(payload, anchor):
            np.testing.assert_array_equal(actual, first, err_msg=f"Pairing differs at {path}")
        np.testing.assert_equal(trial["initial_best"], values[:INITIAL_POINTS].min())
        np.testing.assert_equal(trial["final_best"], values.min())
        objectives_checked += expected_count
        regrets[condition, method].append(validate_regret(values, benchmark.optimum_value))
    return summarize({key: np.stack(values) for key, values in regrets.items()}), objectives_checked


@matplotlib.rc_context(PAPER_RC)
def plot_figure3(path, rows, evaluations, reference_bounds=None):
    curves, limits = defaultdict(list), defaultdict(list)
    for row in rows:
        condition = row["condition"]
        curves[condition, row["method"]].append((int(row["budget"]), float(row["median"])))
        limits[condition].extend(float(row[key]) for key in ("median_ci95_lower", "median_ci95_upper"))

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.1), sharex=True)
    fig.subplots_adjust(left=.10, right=.985, top=.84, bottom=.12, hspace=.22, wspace=.24)
    for row, dimension in enumerate(DIMENSIONS):
        for column, objective in enumerate(OBJECTIVES):
            condition = condition_name(dimension, objective)
            ax = axes[row, column]
            for method, (label, color, linestyle, marker, start) in STYLES.items():
                x, y = zip(*sorted(curves[condition, method]))
                if x != tuple(range(evaluations + 1)) or min(y) <= 0:
                    raise ValueError(f"Incomplete or nonpositive BO curve for {condition}, {method}")
                ax.plot(x, y, color=CURVE_COLORS[color], linestyle=linestyle, label=label,
                        marker=marker, markevery=(start, 8), markersize=3.5,
                        markerfacecolor="white", markeredgewidth=.7)

            values = limits[condition]
            if reference_bounds is not None:
                values = [*reference_bounds[condition], *(y for _, y in curves[condition, SPECTRAL_METHOD])]
            logs = np.log10([min(values), max(values)])
            padding = .05 * (logs[1] - logs[0]) or .02
            lower, upper = np.power(10, logs + [-padding, padding])
            ticks = [0, 10, 20, 30, 40] if evaluations == PAPER_EVALUATIONS else [0, evaluations]
            ax.set(yscale="log", ylim=(lower, upper), xlim=(0, evaluations), xticks=ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if (dimension, objective) == (5, "styblinski_tang") and evaluations == PAPER_EVALUATIONS:
                ax.set_yticks([300, 400])
            elif sum(lower < tick < upper for tick in ax.get_yticks()) < 2:
                powers = range(int(np.floor(logs[0])), int(np.ceil(logs[1])) + 1)
                fallback = [m * 10.0**p for p in powers for m in (1, 2, 5)
                            if lower < m * 10.0**p < upper]
                ax.set_yticks(fallback or np.geomspace(lower, upper, 3)[1:-1])
            if row == 0:
                ax.set_title(OBJECTIVE_NAMES[objective], pad=10, fontweight="normal")
            else:
                ax.set_xlabel("BO evaluations", labelpad=7)
            if column == 0:
                ax.set_ylabel(f"SPD({dimension})", labelpad=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(),
               loc="upper center", bbox_to_anchor=(.5, .98), ncol=len(STYLES), fontsize=10,
               columnspacing=.75, handlelength=2, handletextpad=.6)
    fig.supylabel("Simple regret", x=.015)
    fig.align_ylabels(axes[:, 0])
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_report(output, rows, evaluations, verification, reference_record=None):
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with (figures / "plot_values.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    bounds = None if reference_record is None else reference_record["reference_panel_data_bounds"]
    figure = figures / "figure3.pdf"
    plot_figure3(figure, rows, evaluations, bounds)
    pdf_hash = sha256_file(figure)
    verification.update(figure_pdf_sha256=pdf_hash, curve_rows=len(rows))
    if reference_record is not None:
        verification["figure_byte_match"] = pdf_hash == reference_record["revised_figure_pdf_sha256"]
    write_json(figures / "verification.json", verification)
