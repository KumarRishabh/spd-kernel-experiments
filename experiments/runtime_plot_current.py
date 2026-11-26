"""Plot measured median runtimes and interquartile ranges."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import MaxNLocator

MATERN_ONE_LABEL = "Riemannian Matérn ν=1 (Borovitsky)"
MATERN_ONE_PLOT_MAX_DIM = 60.0
MATERN_THREE_HALVES_LABEL = "Riemannian Matérn ν=3/2 (Borovitsky)"
MATERN_THREE_HALVES_PLOT_MAX_DIM = 48.0
SCALE_SHAPE_LABEL = "Scale-shape kernel"

# Keep archived measurement keys separate from the figure's display names.
PLOT_LABELS = {
    "Beta prime kernel": "Stein Kernel",
    SCALE_SHAPE_LABEL: "Stein scale-shape$^{\\dagger}$",
    "Complex heat kernel": "Complex heat$^{\\dagger}$",
    "Log-Euclidean Gaussian": "Log-Euclidean Gaussian",
    "Log-Euclidean inner product": "Log-Euclidean inner product",
    "Hyperbolic secant determinantal kernel": "Hyperbolic secant\ndeterminantal kernel",
    "Hyperbolic secant product kernel": "Hyperbolic secant\nproduct kernel",
    MATERN_ONE_LABEL: "Real Matérn $\\nu=1$",
    MATERN_THREE_HALVES_LABEL: "Real Matérn $\\nu=3/2$",
}
MATERN_REFERENCE_URL = "https://jmlr.org/papers/v25/23-0115.html"
PLOT_REFERENCE_URLS = {
    "Beta prime kernel": "https://doi.org/10.1090/proc/12953",
    "Log-Euclidean Gaussian": "https://www.cv-foundation.org/openaccess/content_cvpr_2013/html/Jayasumana_Kernel_Methods_on_2013_CVPR_paper.html",
    "Log-Euclidean inner product": "https://www.cv-foundation.org/openaccess/content_iccv_2013/papers/Li_Log-Euclidean_Kernels_for_2013_ICCV_paper.pdf",
    MATERN_ONE_LABEL: MATERN_REFERENCE_URL,
    MATERN_THREE_HALVES_LABEL: MATERN_REFERENCE_URL,
}
CURRENT_WORK_LABELS = {SCALE_SHAPE_LABEL, "Complex heat kernel"}

def end_series_at(
    dims: list[float], seconds: list[float], max_dim: float
) -> tuple[list[float], list[float]]:
    """End a plotted series at max_dim by linear interpolation/extrapolation."""
    kept_dims = [dim for dim in dims if dim <= max_dim]
    kept_seconds = [
        second for dim, second in zip(dims, seconds) if dim <= max_dim
    ]
    if not kept_dims or kept_dims[-1] == max_dim:
        return kept_dims, kept_seconds

    segment = None
    for left, right in zip(range(len(dims) - 1), range(1, len(dims))):
        if dims[left] < max_dim < dims[right]:
            segment = (left, right)
            break
    if segment is None and len(dims) >= 2 and max_dim > dims[-1]:
        segment = (len(dims) - 2, len(dims) - 1)
    if segment is not None:
        left, right = segment
        weight = (max_dim - dims[left]) / (dims[right] - dims[left])
        endpoint = seconds[left] + weight * (seconds[right] - seconds[left])
        kept_dims.append(max_dim)
        kept_seconds.append(endpoint)
    return kept_dims, kept_seconds


def draw_iqr(ax, interval, color):
    dimensions, lower, upper = zip(*interval)
    if len(dimensions) == 1:
        ax.vlines(dimensions, lower, upper, color=color, linewidth=3, alpha=0.26, zorder=2)
    else:
        ax.fill_between(dimensions, lower, upper, color=color, linewidth=0, alpha=0.26, zorder=2)


@matplotlib.rc_context()
def plot(payload: dict, output_dir: Path, yscale: str = "linear", *, paper_style=False) -> None:
    if paper_style:
        from spd_kernels.figure_style import PAPER_RC

        matplotlib.rcParams.update(PAPER_RC)
    else:
        sns.set_theme(
            context="paper", style="whitegrid",
            font="DejaVu Sans", font_scale=1.1,
            rc={"grid.color": "#E5E7EB", "grid.linewidth": 0.6,
                "axes.edgecolor": "#CBD5E1", "pdf.fonttype": 42, "ps.fonttype": 42},
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    # Earlier archives omit "Riemannian" in their Matérn measurement keys.
    aliases = {
        "Matérn ν=1 (Borovitsky)": MATERN_ONE_LABEL,
        "Matérn ν=3/2 (Borovitsky)": MATERN_THREE_HALVES_LABEL,
    }
    results = {aliases.get(label, label): rows for label, rows in payload["results"].items()}
    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor="white")
    colors = {
        "Beta prime kernel": "#3168C6",
        SCALE_SHAPE_LABEL: "#A34B9B",
        "Log-Euclidean Gaussian": "#6B5AA6",
        "Log-Euclidean inner product": "#BE9215",
        "Complex heat kernel": "#E47958",
        "Hyperbolic secant determinantal kernel": "#1A998A",
        "Hyperbolic secant product kernel": "#EDAA55",
        "Riemannian Matérn ν=1 (Borovitsky)": "#CF4B52",
        "Riemannian Matérn ν=3/2 (Borovitsky)": "#2B8468",
    }
    markers = {
        "Beta prime kernel": "o",
        SCALE_SHAPE_LABEL: "^",
        "Log-Euclidean Gaussian": "D",
        "Log-Euclidean inner product": "v",
        "Complex heat kernel": "s",
        "Hyperbolic secant determinantal kernel": "P",
        "Hyperbolic secant product kernel": "^",
        "Riemannian Matérn ν=1 (Borovitsky)": None,
        "Riemannian Matérn ν=3/2 (Borovitsky)": None,
    }
    linestyles = {
        "Riemannian Matérn ν=1 (Borovitsky)": "--",
        "Riemannian Matérn ν=3/2 (Borovitsky)": "--",
    }
    labels = PLOT_LABELS
    if paper_style:
        linestyles.update({"Log-Euclidean Gaussian": "-.",
                           "Log-Euclidean inner product": "--",
                           MATERN_THREE_HALVES_LABEL: ":"})
        labels = {**PLOT_LABELS, "Beta prime kernel": "Stein"}
    plot_order = [
        "Beta prime kernel",
        SCALE_SHAPE_LABEL,
        "Log-Euclidean Gaussian",
        "Log-Euclidean inner product",
        "Complex heat kernel",
        "Hyperbolic secant determinantal kernel",
        "Hyperbolic secant product kernel",
        "Riemannian Matérn ν=1 (Borovitsky)",
        "Riemannian Matérn ν=3/2 (Borovitsky)",
    ]
    plotted = []
    intervals = {}
    linear_ymax = 0.0
    for label in plot_order:
        if label not in results:
            continue
        rows = results[label]
        valid_rows = sorted(
            (row for row in rows if row["median_seconds"] is not None),
            key=lambda row: row["dimension"],
        )
        if not valid_rows:
            continue
        dims = [row["dimension"] for row in valid_rows]
        seconds = [row["median_seconds"] for row in valid_rows]
        linear_ymax = max(linear_ymax, *seconds)
        interval = [
            (row["dimension"], row["q25_seconds"], row["q75_seconds"])
            for row in valid_rows
            if row.get("repeats_used", 0) > 1 and row.get("q25_seconds") is not None
        ]
        if interval:
            draw_iqr(ax, interval, colors[label])
            intervals[label] = interval
            linear_ymax = max(linear_ymax, *(upper for _, _, upper in interval))
        endpoint = {
            MATERN_ONE_LABEL: MATERN_ONE_PLOT_MAX_DIM,
            MATERN_THREE_HALVES_LABEL: MATERN_THREE_HALVES_PLOT_MAX_DIM,
        }.get(label)
        if endpoint is not None and not payload.get("measured_points_only", False):
            dims, seconds = end_series_at(dims, seconds, endpoint)
        plotted.append((label, dims, seconds))
        linewidth = 2.4 if "Matérn" in label else 2.0
        sns.lineplot(
            x=dims, y=seconds, ax=ax,
            estimator=None, errorbar=None, sort=False, legend=False,
            marker=markers[label],
            linestyle=linestyles.get(label, "-"),
            linewidth=matplotlib.rcParams["lines.linewidth"] if paper_style else linewidth,
            markersize=4.6,
            color=colors[label],
            markeredgecolor="white",
            markeredgewidth=0.65,
            zorder=3,
            label=labels.get(label, label),
        )
    if yscale == "log":
        ax.set_yscale("log")
    else:
        if paper_style:
            linear_ymax = max(linear_ymax, max((max(seconds) for _, _, seconds in plotted), default=0.0))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylim(0.0, linear_ymax * (1.03 if paper_style else 1.25) or 1.0)
    ax.set_xlim(left=0.0)
    label_style = {} if paper_style else {"fontsize": 11, "color": "#172033"}
    ax.set_xlabel("Matrix size $N$", labelpad=10, **label_style)
    ax.set_ylabel("Gram matrix runtime (s)", labelpad=10, **label_style)
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    legend_title = "Median and interquartile range (shaded)" if intervals else None
    if paper_style:
        legend = fig.legend(*ax.get_legend_handles_labels(),
                            loc="upper center", bbox_to_anchor=(0.5, 0.98),
                            ncol=4, columnspacing=1.0, handlelength=2.0,
                            title=legend_title, title_fontsize=8)
        fig.canvas.draw()
        legend_bottom = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
        fig.subplots_adjust(left=0.115, right=0.975, bottom=0.14,
                            top=min(0.84, legend_bottom - 0.025))
    else:
        ax.tick_params(axis="both", labelsize=9, colors="#475569", length=3, pad=6)
        sns.despine(ax=ax)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#CBD5E1")
            ax.spines[side].set_linewidth(0.8)
        fig.subplots_adjust(left=0.115, right=0.975, bottom=0.14, top=0.97)
        legend = ax.legend(
            *ax.get_legend_handles_labels(),
            frameon=False, fontsize=7.4, ncol=3, loc="upper left",
            borderaxespad=0.5, columnspacing=1.2, handlelength=2.1,
            handletextpad=0.5, labelspacing=0.35, labelcolor="#334155",
            title=legend_title, title_fontsize=7.4,
        )
    reference_urls = {labels[label]: url for label, url in PLOT_REFERENCE_URLS.items()}
    for text in legend.get_texts():
        url = reference_urls.get(text.get_text())
        if url is not None:
            text.set_url(url)

    # BibTeX citations and the dagger definition belong in the LaTeX caption.

    if yscale == "linear":
        inset = inset_axes(ax, width="36%", height="36%", loc="center right", borderpad=1.1)
        inset_labels = {
            "Beta prime kernel",
            SCALE_SHAPE_LABEL,
            "Log-Euclidean Gaussian",
            "Log-Euclidean inner product",
        }
        inset_seconds = []
        inset_xmin, inset_xmax = 40, 100
        for label, dims, seconds in plotted:
            if label not in inset_labels:
                continue
            inset_seconds.extend(
                second for dim, second in zip(dims, seconds)
                if inset_xmin <= dim <= inset_xmax
            )
            interval = intervals.get(label)
            if interval:
                draw_iqr(inset, interval, colors[label])
                inset_seconds.extend(
                    upper for dim, _, upper in interval if inset_xmin <= dim <= inset_xmax
                )
            inset_linestyle = linestyles.get(label, "-")
            inset_linewidth = 1.2
            inset_markersize = 2.8
            inset_markerfacecolor = colors[label]
            inset_markeredgecolor = colors[label]
            inset_zorder = 2
            if label == "Log-Euclidean Gaussian":
                inset_linewidth = 1.8
                inset_markersize = 4.2
                inset_markerfacecolor = "white"
                inset_markeredgecolor = colors[label]
                inset_zorder = 5
            elif label == "Log-Euclidean inner product":
                inset_linestyle = "--"
                inset_linewidth = 1.8
                inset_markersize = 4.2
                inset_markeredgecolor = colors[label]
                inset_zorder = 6
            sns.lineplot(
                x=dims, y=seconds, ax=inset,
                estimator=None, errorbar=None, sort=False, legend=False,
                marker=markers[label],
                linestyle=inset_linestyle,
                linewidth=inset_linewidth,
                markersize=inset_markersize,
                color=colors[label],
                markerfacecolor=inset_markerfacecolor,
                markeredgecolor=inset_markeredgecolor,
                markeredgewidth=0.8,
                zorder=inset_zorder,
            )
        if inset_seconds:
            inset.set_xlim(inset_xmin, inset_xmax)
            inset_ymax = max(inset_seconds) * 1.18
            inset.set_ylim(0.0, inset_ymax)
            inset.set_facecolor("white" if paper_style else "#F8FAFC")
            inset.set_axisbelow(True)
            inset.grid(axis="x", visible=False)
            inset_color = "black" if paper_style else "#475569"
            inset.tick_params(labelsize=7, colors=inset_color, length=2.5, pad=4)
            inset.set_title(
                "inset zoom", fontsize=8, color=inset_color,
                weight="medium", loc="center", pad=4,
            )
            for spine in inset.spines.values():
                if paper_style:
                    spine.set_visible(True)
                spine.set_color("#aaaaaa" if paper_style else "#CBD5E1")
                spine.set_linewidth(0.7)
            zoom_color = colors["Complex heat kernel"]
            ax.add_patch(Rectangle(
                (inset_xmin, 0.0), inset_xmax - inset_xmin, inset_ymax,
                fill=False, edgecolor=zoom_color, linewidth=1.0, alpha=0.65,
            ))
            for x_value in (inset_xmin, inset_xmax):
                fig.add_artist(ConnectionPatch(
                    xyA=(x_value, 0.0), coordsA=inset.transData,
                    xyB=(x_value, inset_ymax), coordsB=ax.transData,
                    color=zoom_color, linestyle="--", linewidth=1.1, alpha=0.65,
                ))
        else:
            inset.remove()

    fig.savefig(output_dir / "kernel_runtime_comparison.svg")
    fig.savefig(output_dir / "kernel_runtime_comparison.pdf")
    fig.savefig(output_dir / "kernel_runtime_comparison.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text())
    plot(payload, args.output, payload.get("yscale", "linear"))
