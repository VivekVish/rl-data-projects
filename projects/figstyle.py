"""Shared look of the static figures in the three project write-ups.

Light surface, thin marks, recessive hairline grid, text in ink (never in a series color).
Series colors are the first slots of a categorical palette that was checked for
color-vision-deficiency separation in this order; they are assigned by entity and never
cycled. Scatter-like figures use at most the first three.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # blue, orange, aqua, yellow: fixed order
MUTED = "#9a9a9a"  # de-emphasis gray for context marks
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # one hue, light to dark


def apply() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "axes.axisbelow": True, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "legend.frameon": False, "legend.fontsize": 9,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.markersize": 7,
        "xtick.major.size": 0, "ytick.major.size": 0, "figure.dpi": 100, "savefig.dpi": 200,
    })


def title(fig, text: str, subtitle: str = "", y: float = 0.985) -> None:
    """Figure-level headline (the finding) and a secondary line (what is plotted)."""
    fig.text(0.012, y, text, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, y - 0.055, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def interval(ax, y: float, c: dict, color: str, *, label: str | None = None, lw: float = 2.0, size: float = 7.0) -> None:
    """A point with its 95 percent interval on a horizontal value axis (white ring so overlapping marks stay legible)."""
    ax.plot([c["lo"], c["hi"]], [y, y], color=color, lw=lw, solid_capstyle="round", zorder=3)
    ax.plot([c["mean"]], [y], marker="o", ms=size, mfc=color, mec=SURFACE, mew=1.5, lw=0, zorder=4, label=label)


def zero_line(ax, axis: str = "x") -> None:
    (ax.axvline if axis == "x" else ax.axhline)(0, color=AXIS, lw=1.0, zorder=1)


def reference_line(ax, value: float, text: str, axis: str = "x", *, where: float = 0.98, ha: str | None = None) -> None:
    """A named threshold or ceiling: dashed, in secondary ink, never a series color."""
    if axis == "x":
        ax.axvline(value, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        ax.text(value, where, " " + text, transform=ax.get_xaxis_transform(), ha=ha or "left", va="top", fontsize=8.5, color=INK2)
    else:
        ax.axhline(value, color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=2)
        ax.text(where, value, text + " ", transform=ax.get_yaxis_transform(), ha=ha or "right", va="bottom", fontsize=8.5, color=INK2)


def save(fig, path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, **kwargs)
    plt.close(fig)
