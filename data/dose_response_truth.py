"""Ground-truth answers for a dose-response plot, computed from the TRUE parameters.

Never from a fit to the noisy points: the answer must not depend on how the
model, or we, would fit the data. Answers are returned as the JSON-ready dicts
the model is trained to produce; rounding happens only at this last step.
"""

from __future__ import annotations

import math

from dose_response_spec import MIN_SEPARATION, CompoundSpec, PlotSpec

UNIT_FACTOR = {"nM": 1e-9, "uM": 1e-6, "M": 1.0}  # molar value of one axis unit
COMPLETE_TOL = 0.10  # plateau counts as reached when within 10% of the curve's range
IC50_SIG_FIGS = 3
MAX_INHIBITION_DECIMALS = 1


def fourpl(conc_molar: float, c: CompoundSpec) -> float:
    """4-parameter logistic: % inhibition at a given concentration."""
    return c.bottom + (c.top - c.bottom) / (1 + (c.ic50_molar / conc_molar) ** c.hill)


def sig_figs(x: float, n: int = IC50_SIG_FIGS) -> float:
    return float(f"{x:.{n}g}")


def ic50_visible(spec: PlotSpec, c: CompoundSpec) -> bool:
    """True IC50 lies inside the plotted concentration range."""
    return spec.conc_molar[0] <= c.ic50_molar <= spec.conc_molar[-1]


def plateau_fractions(spec: PlotSpec, c: CompoundSpec) -> tuple[float, float]:
    """How far the curve has travelled (0 = bottom, 1 = top) at the lowest and highest concentration."""
    span = c.top - c.bottom
    low = (fourpl(spec.conc_molar[0], c) - c.bottom) / span
    high = (fourpl(spec.conc_molar[-1], c) - c.bottom) / span
    return low, high


def plateaus_reached(spec: PlotSpec, c: CompoundSpec) -> tuple[bool, bool]:
    """(bottom plateau reached at the lowest concentration, top plateau reached at the highest)."""
    low, high = plateau_fractions(spec, c)
    return low <= COMPLETE_TOL, high >= 1 - COMPLETE_TOL


def is_complete(spec: PlotSpec, c: CompoundSpec) -> bool:
    """Both plateaus reached: curve within 10% of its range of the bottom at the lowest
    concentration and of the top at the highest."""
    return all(plateaus_reached(spec, c))


def missing_plateaus(spec: PlotSpec, c: CompoundSpec) -> str | None:
    """Which end of the series lacks a plateau: 'low', 'high', 'both', or None if the curve is complete."""
    low_ok, high_ok = plateaus_reached(spec, c)
    if low_ok and high_ok:
        return None
    return "both" if not low_ok and not high_ok else ("low" if not low_ok else "high")


def is_borderline_complete(spec: PlotSpec, c: CompoundSpec, margin: float = 0.03) -> bool:
    """Either plateau fraction sits within `margin` of the 10% threshold: a human could fairly disagree."""
    low, high = plateau_fractions(spec, c)
    return abs(low - COMPLETE_TOL) < margin or abs(high - (1 - COMPLETE_TOL)) < margin


def max_inhibition(spec: PlotSpec, c: CompoundSpec) -> float:
    """Noise-free curve value at the highest tested concentration (observed, not extrapolated)."""
    return round(fourpl(spec.conc_molar[-1], c), MAX_INHIBITION_DECIMALS)


def most_potent(spec: PlotSpec) -> CompoundSpec | None:
    """Lowest IC50 wins. None if the question is not askable: fewer than 2 compounds,
    or the two lowest IC50s are too close to tell apart on the plot."""
    if len(spec.compounds) < 2:
        return None
    ranked = sorted(spec.compounds, key=lambda c: c.ic50_molar)
    gap = math.log10(ranked[1].ic50_molar / ranked[0].ic50_molar)
    return ranked[0] if gap >= MIN_SEPARATION else None


# ---- answers in the exact JSON shapes the model is trained to emit ----


def answer_ic50(spec: PlotSpec, c: CompoundSpec) -> dict:
    if not ic50_visible(spec, c):
        return {"status": "cannot_determine", "compound": c.name, "ic50": None, "unit": None}
    value = sig_figs(c.ic50_molar / UNIT_FACTOR[spec.unit])
    return {"status": "ok", "compound": c.name, "ic50": value, "unit": spec.unit}


def answer_most_potent(spec: PlotSpec) -> dict | None:
    winner = most_potent(spec)
    return None if winner is None else {"status": "ok", "most_potent": winner.name}


def answer_complete(spec: PlotSpec, c: CompoundSpec) -> dict:
    return {"status": "ok", "compound": c.name, "complete": is_complete(spec, c)}


def answer_max_inhibition(spec: PlotSpec, c: CompoundSpec) -> dict:
    return {"status": "ok", "compound": c.name, "max_inhibition": max_inhibition(spec, c)}
