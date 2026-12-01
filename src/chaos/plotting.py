"""Shared plotting style and a save helper."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

# Okabe-Ito colour-blind-safe cycle.
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

FIGURES_DIR = Path(__file__).resolve().parents[2] / "figures"


def use_headless() -> None:
    """Select the non-interactive Agg backend (call before creating figures)."""
    matplotlib.use("Agg")


def apply_style() -> None:
    """Apply the project-wide matplotlib style."""
    plt.rcParams.update(
        {
            "figure.figsize": (8, 5),
            "axes.prop_cycle": matplotlib.cycler(color=COLORS),
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.labelsize": 12,
            "legend.frameon": False,
            "font.size": 11,
            "mathtext.fontset": "cm",
        }
    )


def savefig(fig: plt.Figure, name: str, dpi: int = 200) -> Path:
    """Save ``fig`` to ``figures/<name>`` (name includes sub-folder), creating folders."""
    path = FIGURES_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
