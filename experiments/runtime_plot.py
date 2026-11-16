"""Draw Figure 1 from recorded Gram matrix timings."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from spd_kernels.figure_style import PAPER_RC
from spd_kernels.runtime import MATERN_ONE_LABEL, MATERN_THREE_HALVES_LABEL, SCALE_SHAPE_LABEL

# Measurement key, display name, color, marker, line style.
SERIES = (
    ("Beta prime kernel", "Stein", "#3168C6", "o", "-"),
    (SCALE_SHAPE_LABEL, r"Stein scale-shape$^{\dagger}$", "#A34B9B", "^", "-"),
    ("Log-Euclidean Gaussian", "Log-Euclidean Gaussian", "#6B5AA6", "D", "-."),
    ("Log-Euclidean inner product", "Log-Euclidean inner product", "#BE9215", "v", "--"),
    ("Complex heat kernel", r"Complex heat$^{\dagger}$", "#E47958", "s", "-"),
    (MATERN_ONE_LABEL, r"Real Matérn $\nu=1$", "#CF4B52", None, "--"),
    (MATERN_THREE_HALVES_LABEL, r"Real Matérn $\nu=3/2$", "#2B8468", None, ":"),
)
ZOOM_COLOR = "#E47958"
REFERENCES = {
    "Stein": "https://doi.org/10.1090/proc/12953",
    "Log-Euclidean Gaussian": "https://www.cv-foundation.org/openaccess/content_cvpr_2013/html/Jayasumana_Kernel_Methods_on_2013_CVPR_paper.html",
    "Log-Euclidean inner product": "https://www.cv-foundation.org/openaccess/content_iccv_2013/papers/Li_Log-Euclidean_Kernels_for_2013_ICCV_paper.pdf",
    r"Real Matérn $\nu=1$": "https://jmlr.org/papers/v25/23-0115.html",
    r"Real Matérn $\nu=3/2$": "https://jmlr.org/papers/v25/23-0115.html",
}


def add_zoom(fig, ax, curves):
    xmin, xmax = 40, 100
    zoom_values = [second for dims, seconds in curves[:4]
                   for dim, second in zip(dims, seconds) if xmin <= dim <= xmax]
    if not zoom_values:
        return
    inset = inset_axes(ax, width="36%", height="36%", loc="center right", borderpad=1.1)
    for index, ((dims, seconds), (_, _, color, marker, style)) in enumerate(zip(curves[:4], SERIES)):
        is_log_euclidean = index >= 2
        sns.lineplot(
            x=dims, y=seconds, ax=inset, estimator=None, errorbar=None, sort=False,
            legend=False, marker=marker, linestyle=style,
            linewidth=1.8 if is_log_euclidean else 1.2,
            markersize=4.2 if is_log_euclidean else 2.8,
            color=color, markerfacecolor="white" if index == 2 else color,
            markeredgecolor=color, markeredgewidth=0.8,
            zorder=(index + 3) if is_log_euclidean else 2,
        )
    ymax = max(zoom_values) * 1.18
    inset.set_xlim(xmin, xmax)
    inset.set_ylim(0.0, ymax)
    inset.set_facecolor("white")
    inset.set_axisbelow(True)
    inset.grid(axis="x", visible=False)
    inset.tick_params(labelsize=7, colors="black", length=2.5, pad=4)
    inset.set_title("inset zoom", fontsize=8, color="black", weight="medium", loc="center", pad=4)
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_color("#aaaaaa")
        spine.set_linewidth(0.7)
    ax.add_patch(Rectangle(
        (xmin, 0.0), xmax - xmin, ymax, fill=False, edgecolor=ZOOM_COLOR, linewidth=1.0, alpha=0.65,
    ))
    for x in (xmin, xmax):
        fig.add_artist(ConnectionPatch(
            xyA=(x, 0.0), coordsA=inset.transData, xyB=(x, ymax), coordsB=ax.transData,
            color=ZOOM_COLOR, linestyle="--", linewidth=1.1, alpha=0.65,
        ))


@matplotlib.rc_context(PAPER_RC)
def plot(timings, destination):
    curves = []
    fig, ax = plt.subplots(figsize=(8.0, 4.8), facecolor="white")
    for key, label, color, marker, style in SERIES:
        rows = (row for row in timings[key] if row["median_seconds"] is not None)
        dims, seconds = zip(*[(row["dimension"], row["median_seconds"]) for row in rows])
        curves.append((dims, seconds))
        sns.lineplot(
            x=dims, y=seconds, ax=ax, estimator=None, errorbar=None, sort=False, legend=False,
            marker=marker, linestyle=style, linewidth=matplotlib.rcParams["lines.linewidth"],
            markersize=4.6, color=color, markeredgecolor="white", markeredgewidth=0.65,
            zorder=3, label=label,
        )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_ylim(0.0, max(max(seconds) for _, seconds in curves) * 1.03 or 1.0)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Matrix size $N$", labelpad=10)
    ax.set_ylabel("Gram matrix runtime (s)", labelpad=10)
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)

    legend = fig.legend(
        *ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.98),
        ncol=4, columnspacing=1.0, handlelength=2.0,
    )
    fig.canvas.draw()
    legend_bottom = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.14, top=min(0.84, legend_bottom - 0.025))
    for label in legend.get_texts():
        if label.get_text() in REFERENCES:
            label.set_url(REFERENCES[label.get_text()])

    add_zoom(fig, ax, curves)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
