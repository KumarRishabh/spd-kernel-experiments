"""Matplotlib settings and kernel colors shared by the manuscript figures."""

PAPER_RC = {
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.55,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "lines.linewidth": 1.65,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "legend.handlelength": 2.5,
    "legend.columnspacing": 1.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

COLORS = {
    "stein": "#0077BB",
    "heat": "#CC7722",
    "cauchy": "#AA3377",
    "random": "#262626",
    "log_euclidean": "#505050",
    "matern": "#707070",
}


def current_work(label):
    return label + r"$^{\dagger}$"
