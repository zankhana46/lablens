"""Draw a PlotSpec as an image. Deterministic: the same spec always gives the same pixels.

Uses matplotlib's Figure class directly (not pyplot): no hidden global state, so it
is safe in multiprocessing workers. Replicate noise comes from the spec's data_seed.
The drawn line is the TRUE curve (same function as the truth module), never a fit.
"""

from __future__ import annotations

import io

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from dose_response_spec import CompoundSpec, PlotSpec
from dose_response_truth import UNIT_FACTOR, fourpl
from rdkit_render import degrade

DPI = 100
UNIT_LABEL = {"nM": "nM", "uM": "µM", "M": "M"}
FIT_POINTS = 200


def replicate_data(spec: PlotSpec) -> list[np.ndarray]:
    """Noisy replicate measurements per compound, shape (points, replicates). Seeded by the spec."""
    rng = np.random.default_rng(spec.data_seed)
    out = []
    for ci, c in enumerate(spec.compounds):
        truth = np.array([fourpl(x, c) for x in spec.conc_molar])
        data = truth[:, None] + rng.normal(0, spec.noise_sd, (len(truth), spec.replicates))
        if spec.outlier is not None and spec.outlier[0] == ci:
            data[spec.outlier[1], 0] += spec.outlier[2]
        out.append(data)
    return out


def _draw_compound(ax, spec: PlotSpec, c: CompoundSpec, data: np.ndarray, x: np.ndarray) -> list[tuple[float, float]]:
    """Draw one compound; return its (x, y) data points and curve samples, for legend placement."""
    color = "black" if spec.grayscale else c.color
    mean = data.mean(axis=1)
    if spec.error_bars == "none":
        ax.plot(x, mean, c.marker, color=color, ms=spec.marker_size, label=c.name)
    else:
        sd = data.std(axis=1, ddof=1)
        err = sd / np.sqrt(spec.replicates) if spec.error_bars == "sem" else sd
        ax.errorbar(x, mean, yerr=err, fmt=c.marker, color=color, capsize=3, ms=spec.marker_size, label=c.name)
    points = list(zip(x, mean, strict=True))
    if spec.show_fit:
        grid = np.logspace(np.log10(spec.conc_molar[0]), np.log10(spec.conc_molar[-1]), FIT_POINTS)
        style = c.linestyle if spec.grayscale else "-"
        curve = [fourpl(g, c) for g in grid]
        ax.plot(grid / UNIT_FACTOR[spec.unit], curve, style, color=color, lw=spec.line_width)
        points += list(zip(grid / UNIT_FACTOR[spec.unit], curve, strict=True))
    return points


def legend_box(spec: PlotSpec, corner: str) -> tuple[float, float, float, float]:
    """Approximate legend rectangle (x0, y0, x1, y1) in axes fractions, with a safety margin."""
    k, fs = len(spec.compounds), spec.font_size - 1
    width_in = max(len(c.name) for c in spec.compounds) * 0.62 * fs / 72 + 0.7
    height_in = k * 1.6 * fs / 72 + 0.25
    w = min(1.0, 1.15 * width_in / (spec.figsize[0] * 0.78))
    h = min(1.0, 1.15 * height_in / (spec.figsize[1] * 0.75))
    return (0.0, 1 - h, w, 1.0) if corner == "upper left" else (1 - w, 0.0, 1.0, h)


def choose_legend_corner(spec: PlotSpec, axes_points: np.ndarray) -> str | None:
    """Preferred corner if no data falls under the legend, else the other corner, else None
    (None = put the legend outside the axes). `axes_points` are data in axes fractions."""
    other = "lower right" if spec.legend_loc == "upper left" else "upper left"
    for corner in (spec.legend_loc, other):
        x0, y0, x1, y1 = legend_box(spec, corner)
        inside = (
            (axes_points[:, 0] >= x0)
            & (axes_points[:, 0] <= x1)
            & (axes_points[:, 1] >= y0)
            & (axes_points[:, 1] <= y1)
        )
        if not inside.any():
            return corner
    return None


def draw(spec: PlotSpec) -> Image.Image:
    """The clean figure, before blur / noise / JPEG."""
    fig = Figure(figsize=spec.figsize, dpi=DPI)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    x = np.array(spec.conc_molar) / UNIT_FACTOR[spec.unit]
    points: list[tuple[float, float]] = []
    for c, data in zip(spec.compounds, replicate_data(spec), strict=True):
        points += _draw_compound(ax, spec, c, data, x)
    ax.set_xscale("log")
    fs = spec.font_size
    ax.set_xlabel(f"Concentration ({UNIT_LABEL[spec.unit]})", fontsize=fs)
    ax.set_ylabel(spec.y_label, fontsize=fs)
    ax.tick_params(labelsize=fs - 1)
    if spec.grid:
        ax.grid(alpha=0.3)
    if spec.name_display == "title":
        ax.set_title(spec.compounds[0].name, fontsize=fs + 1)
    fig.tight_layout()
    outside = False
    if spec.name_display == "legend":
        axes_pts = ax.transAxes.inverted().transform(ax.transData.transform(np.array(points)))
        corner = choose_legend_corner(spec, axes_pts)
        outside = corner is None
        if outside:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=len(spec.compounds), fontsize=fs - 1)
        else:
            ax.legend(loc=corner, fontsize=fs - 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight" if outside else None)
    return Image.open(buf).convert("RGB")


def render(spec: PlotSpec) -> Image.Image:
    return degrade(draw(spec), spec.blur_radius, spec.pixel_noise_sigma, spec.pixel_noise_seed)
