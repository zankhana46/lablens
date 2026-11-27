"""Random specification of one dose-response plot (Task B). No drawing happens here.

A PlotSpec holds everything that is TRUE about a plot (compounds, parameters,
concentrations) and every styling choice, so the plot can be redrawn exactly and
the answers computed from the true parameters (see dose_response_truth.py).

Rules that keep the dataset reproducible:
  * all knobs are drawn unconditionally, in a fixed order, from one seeded RNG;
  * the retry loop for IC50 values comes LAST, so its variable length cannot
    shift any other draw.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

# --- ranges (log10 of molar concentration unless noted) --------------------
N_COMPOUNDS = (1, 2, 3)
N_COMPOUNDS_WEIGHTS = (0.40, 0.35, 0.25)
FOLDS = (2.0, 3.0, math.sqrt(10), 5.0)  # dilution factors; 10-fold cannot give >= 8 points in <= 6 decades
POINTS = range(8, 13)
DECADES = (3.0, 6.0)  # allowed span of the series
HIGHEST_CONC_LOG = (-5.5, -3.0)  # top dose between ~3 uM and 1 mM
UNITS = ("nM", "uM", "M")
HILL = (0.6, 2.5)
TOP = (70.0, 105.0)
BOTTOM = (-5.0, 15.0)
MIN_RANGE = 50.0  # top - bottom
NOISE = (1.0, 8.0)  # SD of replicate noise, in percentage points
HARD_NOISE = (6.0, 10.0)
HARD_FRACTION = 0.15
INCOMPLETE_PROB = 0.25  # per compound: IC50 pushed near an end of the series
OUTSIDE_PROB = 0.08  # per compound: IC50 outside the plotted range entirely
MIN_SEPARATION = 0.5  # log10 units between IC50s on a normal multi-compound plot
HARD_SEPARATION = (0.05, 0.2)
OUTLIER_PROB = 0.10
BLUR_PROB, BLUR_RADIUS = 0.20, (0.4, 1.0)  # plots are mostly clean exports, so degrade less than molecules
PIXEL_NOISE_PROB, PIXEL_NOISE_SIGMA = 0.20, (2.0, 6.0)
JPEG_PROB, JPEG_QUALITY = 0.50, (40, 95)
Y_LABELS = ("% inhibition", "Inhibition (%)", "Percent inhibition", "% Inhibition of activity")
LEGEND_LOCS = ("upper left", "lower right")  # the two corners a rising curve leaves free
MARKERS = ("o", "s", "D", "^", "v")
COLORS = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e")
LINESTYLES = ("-", "--", ":")


@dataclass(frozen=True)
class CompoundSpec:
    name: str
    bottom: float  # % inhibition at zero dose
    top: float  # % inhibition at infinite dose
    ic50_molar: float
    hill: float
    marker: str
    color: str
    linestyle: str


@dataclass(frozen=True)
class PlotSpec:
    plot_id: str
    hard: bool
    compounds: tuple[CompoundSpec, ...]
    conc_molar: tuple[float, ...]  # ascending
    unit: str  # axis unit: nM, uM or M
    replicates: int
    error_bars: str  # "sd", "sem" or "none"
    noise_sd: float
    show_fit: bool
    grayscale: bool
    grid: bool
    name_display: str  # "legend" or "title" (title only for single-compound plots)
    legend_loc: str
    figsize: tuple[float, float]
    font_size: int
    marker_size: float
    line_width: float
    y_label: str
    outlier: tuple[int, int, float] | None  # (compound index, point index, offset in points)
    data_seed: int  # seeds the replicate noise at render time
    blur_radius: float  # 0 = none
    pixel_noise_sigma: float  # 0 = none
    pixel_noise_seed: int
    jpeg_quality: int | None  # None = PNG

    def to_dict(self) -> dict:
        return asdict(self)


def _names(rng: random.Random, k: int) -> list[str]:
    style = rng.choice(["cpd", "letter", "code"])
    if style == "cpd":
        return [f"Cpd-{n}" for n in rng.sample(range(1, 40), k)]
    if style == "letter":
        return [f"Compound {c}" for c in rng.sample("ABCDEFGH", k)]
    return [f"CHEM-{n}" for n in rng.sample(range(1000, 9999), k)]


def _series(rng: random.Random) -> tuple[list[float], float]:
    """Return (ascending molar concentrations, log10 of the lowest one)."""
    feasible = [(n, f) for n in POINTS for f in FOLDS if DECADES[0] <= (n - 1) * math.log10(f) <= DECADES[1]]
    n, fold = rng.choice(feasible)
    high_log = rng.uniform(*HIGHEST_CONC_LOG)
    step = math.log10(fold)
    return [10 ** (high_log - step * i) for i in range(n)][::-1], high_log - step * (n - 1)


PLATEAU_LOG = math.log10(9)  # curve is within 10% of a plateau 0.954/hill decades from the IC50
SLACK = 0.15  # extra margin so a complete curve is not borderline


def _margin(hill: float, extra: float = 0.0) -> float:
    return PLATEAU_LOG / hill + SLACK + extra


def _min_hill(low: float, high: float, extra: float = 0.0) -> float:
    """Shallowest hill whose plateaus both fit inside this series."""
    return PLATEAU_LOG / ((high - low) / 2 - SLACK - extra)


def _draw_ic50_log(rng: random.Random, low: float, high: float, hill: float) -> tuple[float, bool]:
    """One compound's log10 IC50 and whether it is 'normal' (meant to give a complete curve).

    Mostly mid-range with room for both plateaus; sometimes near an end (incomplete on
    purpose) or off the plot entirely."""
    r = rng.random()
    side = rng.random() < 0.5
    if r < OUTSIDE_PROB:
        return (rng.uniform(high + 0.3, high + 1.5) if side else rng.uniform(low - 1.5, low - 0.3)), False
    if r < OUTSIDE_PROB + INCOMPLETE_PROB:
        return (rng.uniform(high - 0.6, high - 0.1) if side else rng.uniform(low + 0.1, low + 0.6)), False
    m = _margin(max(hill, _min_hill(low, high)))
    return rng.uniform(low + m, high - m), True


def _ic50s(
    rng: random.Random, hills: list[float], low: float, high: float, hard: bool
) -> tuple[list[float], list[float]]:
    """Return (log10 IC50 per compound, final hill per compound); hills are raised only
    where a normal compound would otherwise be unable to show both plateaus."""
    k = len(hills)
    if hard:  # deliberately close: IC50s within 0.05-0.2 log units of the first
        hills = [max(h, _min_hill(low, high, HARD_SEPARATION[1])) for h in hills]
        m = _margin(min(hills), HARD_SEPARATION[1])
        base = rng.uniform(low + m, high - m)
        logs = [base] + [base + rng.choice([-1, 1]) * rng.uniform(*HARD_SEPARATION) for _ in range(k - 1)]
        return logs, hills
    for _ in range(1000):
        draws = [_draw_ic50_log(rng, low, high, h) for h in hills]
        logs = [d[0] for d in draws]
        if all(abs(a - b) >= MIN_SEPARATION for i, a in enumerate(logs) for b in logs[i + 1 :]):
            floor = _min_hill(low, high)
            return logs, [max(h, floor) if normal else h for h, (_, normal) in zip(hills, draws, strict=True)]
    raise ValueError("could not place well-separated IC50 values")


def sample_spec(seed: int, plot_id: str) -> PlotSpec:
    rng = random.Random(f"{seed}:dose_response:{plot_id}")

    # ---- fixed-order, unconditional knobs ----
    hard = rng.random() < HARD_FRACTION
    k = rng.choices(N_COMPOUNDS, N_COMPOUNDS_WEIGHTS)[0]
    conc, low = _series(rng)
    high = math.log10(conc[-1])
    unit = rng.choice(UNITS)
    replicates = rng.randint(2, 4)
    bars_roll, sem_roll = rng.random(), rng.random()
    error_bars = "none" if bars_roll < 0.15 else ("sem" if sem_roll < 0.5 else "sd")
    noise_sd = rng.uniform(*(HARD_NOISE if hard else NOISE))
    show_fit = rng.random() < 0.8
    grayscale = rng.random() < 0.2
    grid = rng.random() < 0.5
    title_roll = rng.random()
    name_display = "title" if (k == 1 and title_roll < 0.5) else "legend"
    legend_loc = rng.choice(LEGEND_LOCS)
    figsize = (round(rng.uniform(4.5, 6.5), 2), round(rng.uniform(3.5, 5.0), 2))
    font_size = rng.choice([8, 9, 10, 11, 12])
    marker_size = round(rng.uniform(4.0, 7.0), 1)
    line_width = round(rng.uniform(1.0, 2.0), 2)
    y_label = rng.choice(Y_LABELS)
    outlier_roll, outlier_c, outlier_p, outlier_mag = rng.random(), rng.random(), rng.random(), rng.uniform(25, 40)
    outlier_sign = rng.choice([-1, 1])
    data_seed = rng.getrandbits(32)
    blur_roll, blur_radius = rng.random(), rng.uniform(*BLUR_RADIUS)
    noise_roll, pixel_noise_sigma, pixel_noise_seed = rng.random(), rng.uniform(*PIXEL_NOISE_SIGMA), rng.getrandbits(32)
    jpeg_roll, jpeg_quality = rng.random(), rng.randint(*JPEG_QUALITY)
    names = _names(rng, k)
    markers = rng.sample(MARKERS, k)
    colors = rng.sample(COLORS, k)
    shapes = [(rng.uniform(*TOP), rng.uniform(*BOTTOM), rng.uniform(*HILL)) for _ in range(k)]
    hard_hills = [rng.choice([rng.uniform(0.6, 0.8), rng.uniform(2.0, 2.5)]) for _ in range(k)]

    # ---- IC50 placement last: variable number of draws ----
    hills = hard_hills if hard else [sh[2] for sh in shapes]
    ic50_logs, hills = _ic50s(rng, hills, low, high, hard)

    compounds = []
    for i in range(k):
        top, bottom, _ = shapes[i]
        top = max(top, bottom + MIN_RANGE)
        compounds.append(
            CompoundSpec(
                name=names[i],
                bottom=round(bottom, 2),
                top=round(top, 2),
                ic50_molar=10 ** ic50_logs[i],
                hill=round(hills[i], 2),
                marker=markers[i],
                color=colors[i],
                linestyle=LINESTYLES[i],
            )
        )
    outlier = None
    if outlier_roll < OUTLIER_PROB:
        outlier = (int(outlier_c * k), int(outlier_p * len(conc)), outlier_sign * outlier_mag)

    return PlotSpec(
        plot_id=plot_id,
        hard=hard,
        compounds=tuple(compounds),
        conc_molar=tuple(conc),
        unit=unit,
        replicates=replicates,
        error_bars=error_bars,
        noise_sd=round(noise_sd, 2),
        show_fit=show_fit,
        grayscale=grayscale,
        grid=grid,
        name_display=name_display,
        legend_loc=legend_loc,
        figsize=figsize,
        font_size=font_size,
        marker_size=marker_size,
        line_width=line_width,
        y_label=y_label,
        outlier=outlier,
        data_seed=data_seed,
        blur_radius=round(blur_radius, 2) if blur_roll < BLUR_PROB else 0.0,
        pixel_noise_sigma=round(pixel_noise_sigma, 2) if noise_roll < PIXEL_NOISE_PROB else 0.0,
        pixel_noise_seed=pixel_noise_seed,
        jpeg_quality=jpeg_quality if jpeg_roll < JPEG_PROB else None,
    )
