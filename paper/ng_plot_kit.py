#!/usr/bin/env python3
"""ng_plot_kit — Nature Genetics style matplotlib helper for CSBL reports & papers."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

MM_TO_IN = 1.0 / 25.4

# Colorblind-safe Okabe-Ito / Nature Portfolio muted palette
NG_PALETTE = {
    "navy": "#1B365D",
    "blue": "#0072B2",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#5A6776",
    "light_gray": "#D8DEE6",
    "bg_panel": "#F7F9FC",
    "ink": "#1A222D",
}

SERIES_COLORS = [
    NG_PALETTE["blue"],
    NG_PALETTE["vermilion"],
    NG_PALETTE["teal"],
    NG_PALETTE["purple"],
    NG_PALETTE["amber"],
    NG_PALETTE["slate"],
]


def _pick_sans_fonts(korean: bool = False) -> list[str]:
    avail = {f.name for f in fm.fontManager.ttflist}
    if korean:
        prefs = [
            "NanumGothic",
            "NanumBarunGothic",
            "AppleGothic",
            "Arial Unicode MS",
            "DejaVu Sans",
        ]
    else:
        prefs = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    chosen = [p for p in prefs if p in avail]
    return chosen or ["DejaVu Sans"]


def apply_ng_style(korean: bool = False) -> None:
    """Apply Nature Genetics publication-grade matplotlib rcParams."""
    fonts = _pick_sans_fonts(korean=korean)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": fonts,
            "axes.unicode_minus": False,
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "axes.labelcolor": NG_PALETTE["ink"],
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "xtick.color": NG_PALETTE["ink"],
            "ytick.color": NG_PALETTE["ink"],
            "legend.fontsize": 6.5,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": NG_PALETTE["ink"],
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.3,
            "lines.markersize": 4.2,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            # Keep text editable in Illustrator/Inkscape/Figma
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def figure_mm(width_mm: float = 180.0, height_mm: float = 125.0, dpi: int = 300):
    """Create a matplotlib figure sized in millimeters (Nature 2-col = 180 mm)."""
    return plt.figure(figsize=(width_mm * MM_TO_IN, height_mm * MM_TO_IN), dpi=dpi)


def add_panel_label(ax, letter: str, x: float = -0.14, y: float = 1.08, fontsize: float = 9.5):
    """Place lowercase bold Nature-style panel letter (a, b, c, d)."""
    ax.text(
        x,
        y,
        letter.lower(),
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=NG_PALETTE["ink"],
        va="bottom",
        ha="left",
    )


def add_stat_bracket(
    ax, x1: float, x2: float, y: float, h: float, text: str, fontsize: float = 6.3
):
    """Draw a crisp statistical significance bracket between x1 and x2."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.75, color=NG_PALETTE["ink"], clip_on=False)
    ax.text(
        (x1 + x2) * 0.5,
        y + h * 1.15,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=NG_PALETTE["ink"],
    )


def save_dual(fig, out_prefix: str, dpi: int = 300) -> tuple[str, str]:
    """Save both high-res PNG and editable-text SVG."""
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    png_path = f"{out_prefix}.png"
    svg_path = f"{out_prefix}.svg"
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(svg_path)
    plt.close(fig)
    return png_path, svg_path
