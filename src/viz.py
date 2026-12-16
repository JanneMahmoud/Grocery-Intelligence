"""
viz.py
------
Small helpers for the static figures in the notebooks (matplotlib).
All figures use the same dark grocery theme as the dashboard and are saved
to outputs/figures/ for the report.
"""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from src.config import BRAND, FIGURES_DIR, SEQUENTIAL, SERIES

BRASS_CMAP = LinearSegmentedColormap.from_list("brass", SEQUENTIAL)

plt.rcParams.update({
    "figure.facecolor": BRAND["surface"],
    "axes.facecolor": BRAND["surface"],
    "savefig.facecolor": BRAND["surface"],
    "axes.edgecolor": "#4A463E",
    "axes.labelcolor": BRAND["cream"],
    "axes.titlecolor": BRAND["cream"],
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "axes.grid": True,
    "grid.color": "#3A3731",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": BRAND["muted"],
    "ytick.color": BRAND["muted"],
    "text.color": BRAND["cream"],
    "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    "figure.dpi": 110,
})


def new_figure(width=9, height=4.5):
    fig, ax = plt.subplots(figsize=(width, height))
    return fig, ax


def save_figure(fig, name):
    """Save to outputs/figures/<name>.png and show it in the Interactive Window."""
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150)
    plt.show()
    plt.close(fig)


def thousands(x, _pos=None):
    """Axis formatter: 1500000 -> 1.5M, 25000 -> 25K."""
    if abs(x) >= 1e6:
        return f"{x / 1e6:.1f}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:.0f}"


def short(text, max_chars=38):
    """Shorten long product names for chart labels: 'Organic Lightly Salted Sea...'."""
    text = str(text)
    return text if len(text) <= max_chars else text[: max_chars - 1].rstrip() + "…"
