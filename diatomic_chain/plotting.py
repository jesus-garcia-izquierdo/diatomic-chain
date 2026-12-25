"""
plotting.py
===========

Shared matplotlib style: the same physical object always has the same colour
(acoustic branch blue, optical branch orange, exact result black, Debye teal,
Einstein violet, Debye + Einstein ochre), in every figure and in the notes.

``ROLE_COLORS`` is a plain dict from meaning to hex string, so that scripts
ask for "acoustic" and never for a colour code.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager  # noqa: F401  (registers mpl.font_manager)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.transforms import Bbox

from .figure_labels import FIGURE_NAMES, translate_figure

PALETTE = {
    "blue": "#1D4FBF",
    "orange": "#D9480F",
    "teal": "#0E8F86",
    "violet": "#8E44C9",
    "ochre": "#B7791F",
}

INK = "#141414"
INK_2 = "#4A4A4A"
INK_3 = "#8C8C8C"
GRID = "#E6E6E6"

# Meaning -> colour. The same code is used in the theory notes.
ROLE_COLORS = {
    "acoustic": PALETTE["blue"],
    "optical": PALETTE["orange"],
    "exact": INK,
    "debye": PALETTE["teal"],
    "einstein": PALETTE["violet"],
    "hybrid": PALETTE["ochre"],
    "simulation": PALETTE["teal"],
    "classical": INK_3,
}

SERIES = [PALETTE["blue"], PALETTE["orange"], PALETTE["teal"], PALETTE["violet"]]

# Light -> dark sequential ramp for heat maps (one hue: magnitude, not identity).
HEAT = mpl.colors.LinearSegmentedColormap.from_list(
    "heat", ["#FFFFFF", "#CFE3EA", "#6FA9BC", "#0F6674", "#062C33"])


def use_style() -> None:
    """Apply the project style to matplotlib (call once per script)."""
    available = {f.name for f in mpl.font_manager.fontManager.ttflist}
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.family": "Inter" if "Inter" in available else "DejaVu Sans",
        "font.size": 8.5,
        "mathtext.fontset": "stix",
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "lines.linewidth": 1.6,
        "lines.markersize": 4,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "legend.handlelength": 1.6,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 3,
    })


def zone_ticks(ax, a: float = 1.0, half: bool = False) -> None:
    """Label the k axis with the special points of the Brillouin zone."""
    if half:
        ax.set_xticks([0, 0.5 * np.pi / a, np.pi / a], ["0", r"$\pi/2a$", r"$\pi/a$"])
        ax.set_xlim(0, np.pi / a)
    else:
        ax.set_xticks([-np.pi / a, 0, np.pi / a], [r"$-\pi/a$", "0", r"$\pi/a$"])
        ax.set_xlim(-np.pi / a, np.pi / a)


def _save_edition(fig, png: Path, notes: Path, groups) -> None:
    """One language: the whole figure as PNG and every panel as PDF."""
    png.parent.mkdir(parents=True, exist_ok=True)
    notes.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png)
    to_inches = fig.dpi_scale_trans.inverted()
    renderer = fig.canvas.get_renderer()
    for letter, axes in zip("abcdefgh", groups):
        box = Bbox.union([ax.get_tightbbox(renderer) for ax in axes])
        box = box.transformed(to_inches).padded(0.02)
        # no timestamps: the same data always produce the same file
        fig.savefig(f"{notes}_{letter}.pdf", bbox_inches=box,
                    metadata={"CreationDate": None})


def save(fig, directory: Path, name: str, groups=None) -> None:
    """Whole figure as PNG (README) and every panel as a vector PDF (LaTeX notes),
    first in Spanish and then in English.

    Spanish: figures/<name>.png and documents_spanish/figs/<name>_a.pdf...
    English: figures/en/<name>.png and documents_english/figs/<name>_a.pdf...

    The notes are typeset in narrow columns, so each panel is cropped from the
    figure and stored inside the folder of the notes, which can then be compiled
    on its own (for example in Overleaf).

    groups : list of lists of axes, one list per panel. By default every axes
    is a panel, and a colour bar belongs to the axes drawn just before it.
    """
    if groups is None:
        groups = []
        for ax in fig.axes:
            if ax.get_label() == "<colorbar>":
                groups[-1].append(ax)
            else:
                groups.append([ax])
    root, english = directory.parent, FIGURE_NAMES[name]
    _save_edition(fig, directory / f"{name}.png", root / "documents_spanish" / "figs" / name, groups)
    translate_figure(fig)
    _save_edition(fig, directory / "en" / f"{english}.png", root / "documents_english" / "figs" / english, groups)
    plt.close(fig)


def save_gif(fig, frame, frames: int, fps: int, directory: Path, name: str) -> None:
    """Animation in both languages: figures/<name>.gif and figures/en/<name>.gif.

    ``frame(i)`` draws frame i. In the English edition the labels are translated
    after each frame, because the function may write the titles again.
    """
    def english_frame(i):
        frame(i)
        translate_figure(fig)

    (directory / "en").mkdir(parents=True, exist_ok=True)
    for draw, path in ((frame, directory / f"{name}.gif"),
                       (english_frame, directory / "en" / f"{FIGURE_NAMES[name]}.gif")):
        FuncAnimation(fig, draw, frames=frames).save(path, PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
