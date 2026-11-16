"""Render the two panels of Figure 2 from a table of rejection counts."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator

from spd_kernels.figure_style import COLORS, PAPER_RC, current_work

STYLES = {
    "max_cauchy": (current_work("Gamma"), COLORS["cauchy"], "-"),
    "max_beta_prime": ("Stein", COLORS["stein"], "--"),
    "max_complex_heat": (current_work("Complex heat"), COLORS["heat"], "-."),
    "max_borovitsky": ("Real Matérn", COLORS["matern"], ":"),
}


@matplotlib.rc_context()
def draw_figure(rows, output):
    """Render the two power panels from their observed rates and Wilson intervals."""
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5, "legend.fontsize": 8.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#555555", "axes.linewidth": .65,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600,
    })
    matplotlib.rcParams.update(PAPER_RC)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.95))
    fig.subplots_adjust(left=.115,
                        right=.955, bottom=.18, top=.84, wspace=.30)
    handles, displayed = [], []
    for panel, ax in enumerate(axes):
        x_min, x_max = ((.95, 1.05) if panel == 0 else (.995, 1.005))
        for family, (label, colour, linestyle) in STYLES.items():
            group = sorted([row for row in rows if row["kernel"] == family], key=lambda row: float(row["r"]))
            x = np.array([float(row["r"]) for row in group])
            values = np.array([float(row["rejection_rate"]) for row in group])
            interpolator = PchipInterpolator(x, values, extrapolate=False)
            grid = np.unique(np.r_[np.linspace(x_min, x_max, 2001), x[(x >= x_min) & (x <= x_max)]])
            smooth = interpolator(grid)
            low = np.maximum(0.0, smooth - PchipInterpolator(x, values - np.array([float(row["wilson_low"]) for row in group]))(grid))
            high = np.minimum(1.0, smooth + PchipInterpolator(x, np.array([float(row["wilson_high"]) for row in group]) - values)(grid))
            residual = float(np.max(np.abs(interpolator(x)-values)))
            assert residual < 1e-14
            assert np.all(np.isfinite(smooth)) and np.all((smooth >= 0) & (smooth <= 1))
            assert np.all(low <= smooth + 1e-14) and np.all(smooth <= high + 1e-14)
            ax.fill_between(grid, low, high, color=colour, alpha=.055, linewidth=0, zorder=1)
            line, = ax.plot(grid, smooth, color=colour, linestyle=linestyle,
                            linewidth=matplotlib.rcParams["lines.linewidth"],
                            label=label, zorder=3)
            if panel == 0:
                handles.append(line)
            displayed.extend({"panel": panel+1, "kernel": family, "r": float(rv),
                              "interpolated_rate": float(rate), "interpolated_wilson_low": float(lo),
                              "interpolated_wilson_high": float(hi)}
                             for rv, rate, lo, hi in zip(grid, smooth, low, high))
        ax.axvline(1, color="#808080", linestyle=(0, (2, 3)), linewidth=.7, zorder=0)
        ax.axhline(.05, color="#666666", linestyle=(0, (2, 3)), linewidth=.75, zorder=0)
        ax.set_xlabel("$r$", labelpad=2)
        ax.set_ylabel("Rejection rate", labelpad=3)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_axisbelow(True)
        ax.text(.035, .945, "(a)" if panel == 0 else "(b)", transform=ax.transAxes,
                ha="left", va="top", fontsize=9)
    axes[0].set(xlim=(.948, 1.052), ylim=(0, 1.03))
    axes[0].set_xticks([.95, 1., 1.05], ["0.95", "1.00", "1.05"])
    axes[0].set_yticks([0, .25, .5, .75, 1])
    axes[1].set(xlim=(.9948, 1.0052), ylim=(0, .43))
    axes[1].set_xticks([.995, 1., 1.005], ["0.995", "1.000", "1.005"])
    axes[1].set_yticks([0, .1, .2, .3, .4])
    axes[1].set_ylabel("")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.535, .995),
               ncol=4, frameon=False, handlelength=2.5, handletextpad=.55, columnspacing=1.4)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = []
    for ax in axes:
        texts.extend([ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts])
    texts.extend(fig.legends[0].get_texts())
    for text in texts:
        box = text.get_window_extent(renderer=renderer)
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, text.get_text()
    fig.savefig(output, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return displayed
