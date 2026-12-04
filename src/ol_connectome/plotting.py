"""Shared figure style and drawing helpers (all figure text in English)."""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, FancyBboxPatch, RegularPolygon

from . import config as C

CMAP_SEQ = LinearSegmentedColormap.from_list("ol_blues", C.BLUES)
CMAP_DIV = LinearSegmentedColormap.from_list("ol_diverging", C.DIVERGING)
HEX_RADIUS = 1 / np.sqrt(3)          # touching hexagons for unit column spacing


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "svg.fonttype": "none",
        "font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8a8a", "axes.labelcolor": C.TEXT, "xtick.color": C.TEXT2, "ytick.color": C.TEXT2,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def save(fig, name: str, folder: Path = C.FIG_DIR):
    """Save as PNG (300 dpi) and SVG (editable text)."""
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{name}.{ext}", facecolor="white")
    print(f"saved: {folder.relative_to(C.RESULTS_DIR.parent) if C.RESULTS_DIR.parent in folder.parents else folder}"
          f"/{name}.png | .svg")


def hex_receptive_field(ax, center, tm1_xy, weights, lattice_xy, radius=6, orientation=None,
                        sigma_major=None, sigma_minor=None, predicted_axis=None, title=None):
    """Hexagonal mosaic around ``center``: one hexagon per column, coloured by synapse count."""
    d = np.hypot(lattice_xy[:, 0] - center[0], lattice_xy[:, 1] - center[1])
    near = lattice_xy[d <= radius]
    w_at = {tuple(np.round(p, 3)): w for p, w in zip(tm1_xy, weights)}
    vmax = max(weights) if len(weights) else 1
    for x, y in near:
        w = w_at.get((round(x, 3), round(y, 3)), 0)
        ax.add_patch(RegularPolygon((x, y), 6, radius=HEX_RADIUS * 0.97, orientation=np.pi / 6,
                                    facecolor=CMAP_SEQ(w / vmax) if w > 0 else C.GREY_LIGHT,
                                    edgecolor="white", lw=0.8))
    if orientation is not None and np.isfinite(orientation):
        ax.add_patch(Ellipse(center, 4 * sigma_major, max(4 * sigma_minor, 0.2), angle=orientation,
                             fill=False, ec=C.TEXT, lw=1.8))
    if predicted_axis:
        a, L = np.deg2rad(C.HEX_AXES[predicted_axis]), radius * 0.95
        ax.plot(center[0] + np.array([-L, L]) * np.cos(a), center[1] + np.array([-L, L]) * np.sin(a),
                ls="--", color=C.TEXT2, lw=1)
    ax.set_xlim(center[0] - radius - 0.6, center[0] + radius + 0.6)
    ax.set_ylim(center[1] - radius - 0.6, center[1] + radius + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left")
    return vmax


# -----------------------------------------------------------------------------
# Slide-style panels (16:9)
# -----------------------------------------------------------------------------
SLIDE_W, SLIDE_H = 13.333, 7.5


def new_slide(title, subtitle=None, number=None, footer="Data: FlyWire FAFB v783 · Tm1 → Dm3 → TmY"):
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H))
    fig.text(0.04, 0.925, title, fontsize=24, fontweight="bold", color=C.TEXT, va="center")
    if subtitle:
        fig.text(0.04, 0.868, subtitle, fontsize=14, color=C.TEXT2, va="center")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.835, 0.835], color="#d9d9d9", lw=1))
    if number:
        fig.text(0.96, 0.03, str(number), fontsize=11, color=C.TEXT2, ha="right")
    fig.text(0.04, 0.03, footer, fontsize=10, color=C.TEXT2)
    return fig


def card(fig, x, y, w, h, title=None, text=None, color=None, size=12.5):
    """Rounded text box in figure coordinates; text is wrapped to the box width."""
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                  transform=fig.transFigure, fc="#f6f6f6", ec="#d9d9d9", lw=1))
    if color:
        fig.add_artist(FancyBboxPatch((x, y + h - 0.008), w, 0.008, boxstyle="square,pad=0",
                                      transform=fig.transFigure, fc=color, ec="none"))
    yy = y + h - 0.035
    if title:
        fig.text(x + 0.015, yy, title, fontsize=size + 2, fontweight="bold", color=C.TEXT, va="top")
        yy -= 0.055
    if text:
        width = max(18, int((w - 0.035) * SLIDE_W * 72 / (size * 0.53)))
        body = "\n".join(textwrap.fill(par, width) for par in text.split("\n"))
        fig.text(x + 0.015, yy, body, fontsize=size, color=C.TEXT, va="top", linespacing=1.35)


def big_number(fig, x, y, value, label, color="#257de0"):
    fig.text(x, y, value, fontsize=34, fontweight="bold", color=color, va="bottom")
    fig.text(x, y - 0.012, label, fontsize=11.5, color=C.TEXT2, va="top", linespacing=1.3)


def image(fig, path: Path, x, y, w, h, caption=None):
    ax = fig.add_axes([x, y, w, h])
    ax.set_axis_off()
    if path.exists():
        ax.imshow(plt.imread(path), interpolation="lanczos")
    else:
        ax.text(0.5, 0.5, f"missing figure:\n{path.name}", ha="center", va="center", color=C.TEXT2,
                fontsize=11, transform=ax.transAxes)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#d9d9d9", ls="--"))
    if caption:
        fig.text(x, y - 0.012, caption, fontsize=10.5, color=C.TEXT2, va="top")
    return ax
