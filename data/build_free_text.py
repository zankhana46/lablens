"""Build the free-text eval set: open questions about the Task B test plots, each with a RUBRIC.

    uv run python data/build_free_text.py          # -> data/datasets/free_text/test.jsonl + manifest.json

Free-text answers cannot be string-matched, so each item carries 1-3 yes/no FACTS an answer must
satisfy (for example "names Cpd-3 as the more potent compound"). A judge (or a person) marks each fact
met / not met. Every fact comes from the TRUE plot parameters, and plots are only used when the fact is
clear-cut: potency gaps of at least 0.5 log10, curves not sitting on the completeness threshold, hill
slopes that are clearly steep or clearly gradual. Numeric facts store an accepted range.

Images are the existing Task B test plots (never trained on); only the questions are new.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Callable
from pathlib import Path

from dose_response_spec import MIN_SEPARATION, PlotSpec, sample_spec
from dose_response_truth import UNIT_FACTOR, ic50_visible, is_borderline_complete, is_complete, missing_plateaus

TASK = "free_text_qa"
SEED = 42
PER_TYPE = 40
RATIO_FACTOR = 2.0  # a stated potency ratio is accepted within this factor (0.3 log10, as for IC50 in Task B)
TOP_TOLERANCE = 5.0  # percentage points (as for max inhibition in Task B)
CONC_FACTOR = 2.0  # stated concentration limits are accepted within this factor
STEEP_MIN, GRADUAL_MAX = 1.5, 0.9  # hill slopes in between are ambiguous, so never asked
ANSWER_HINT = " Answer in 2-4 sentences."
SOURCE = Path("datasets/dose_response/test.jsonl")
OUT_DIR = Path("datasets/free_text")
GENERATOR_FILES = ["build_free_text.py", "dose_response_truth.py", "dose_response_spec.py"]

MISSING_TEXT = {
    "low": "the bottom plateau (lowest concentrations) is missing",
    "high": "the top plateau (highest concentrations) is missing",
    "both": "both plateaus are missing",
}


def fmt(x: float) -> str:
    """3 significant figures, plain digits where possible (13600, not 1.36e+04), for people reading the sheet."""
    return f"{float(f'{x:.3g}'):g}"


def fact(
    key: str,
    statement: str,
    truth: str,
    accepted: str | None = None,
    bounds: tuple[float, float] | None = None,
    quantity: str | None = None,
) -> dict:
    """One rubric fact. Numeric facts also carry exact `bounds` and a `quantity` description so a judge only has
    to READ the stated number and code does the comparison (small language models are unreliable at it)."""
    out: dict = {"key": key, "statement": statement, "truth": truth, "accepted": accepted}
    if bounds is not None:
        out["bounds"] = [bounds[0], bounds[1]]
        out["quantity"] = quantity
    return out


def item(question: str, facts: list[dict], **extra: object) -> dict:
    return {"question": question + ANSWER_HINT, "facts": facts, **extra}


# ------------------------------------------------------------------ one builder per question type
# Each returns None when the plot has nothing clear-cut to ask. `index` = items already accepted
# for this type (used to balance complete / incomplete curves).


def potency_ratio(spec: PlotSpec, rng: random.Random, index: int) -> dict | None:
    ranked = sorted(spec.compounds, key=lambda c: c.ic50_molar)
    if len(ranked) < 2 or math.log10(ranked[1].ic50_molar / ranked[0].ic50_molar) < MIN_SEPARATION:
        return None
    winner = ranked[0]
    others = [c for c in ranked[1:] if ic50_visible(spec, c)]
    if not ic50_visible(spec, winner) or not others:
        return None
    other = rng.choice(others)
    ratio = other.ic50_molar / winner.ic50_molar
    low, high = ratio / RATIO_FACTOR, ratio * RATIO_FACTOR
    names = [winner.name, other.name]
    rng.shuffle(names)
    return item(
        f"Compare {names[0]} and {names[1]}: which one is more potent, and roughly how many times more potent is it?",
        [
            fact("more_potent", f"Names {winner.name} as the more potent compound", winner.name),
            fact(
                "ratio",
                f"States a potency ratio within a factor of {fmt(RATIO_FACTOR)} of the true ratio",
                f"{fmt(ratio)}x",
                f"{fmt(low)}x to {fmt(high)}x",
                bounds=(low, high),
                quantity="how many times more potent the answer says the more potent compound is, as a plain number",
            ),
        ],
        compounds=[winner.name, other.name],
    )


def ranking(spec: PlotSpec, rng: random.Random, index: int) -> dict | None:
    ranked = sorted(spec.compounds, key=lambda c: c.ic50_molar)
    if len(ranked) != 3:
        return None
    gaps = [math.log10(b.ic50_molar / a.ic50_molar) for a, b in zip(ranked, ranked[1:], strict=False)]
    if min(gaps) < MIN_SEPARATION:
        return None
    order = " > ".join(c.name for c in ranked)
    return item(
        "Rank the compounds from most potent to least potent.",
        [fact("order", "Gives the complete, correct order from most to least potent", order)],
        compounds=[c.name for c in ranked],
    )


def curve_shape(spec: PlotSpec, rng: random.Random, index: int) -> dict | None:
    eligible = [
        c
        for c in spec.compounds
        if is_complete(spec, c)
        and not is_borderline_complete(spec, c)
        and (c.hill >= STEEP_MIN or c.hill <= GRADUAL_MAX)
    ]
    if not eligible:
        return None
    c = rng.choice(eligible)
    steepness = "steep" if c.hill >= STEEP_MIN else "gradual"
    return item(
        f"Describe the dose-response curve of {c.name}: at what % inhibition does it level off at high concentration, "
        "and is the transition from low to high inhibition steep or gradual?",
        [
            fact(
                "top_plateau",
                f"States a top plateau within {fmt(TOP_TOLERANCE)} points of the true value",
                f"{c.top:.1f}%",
                f"{c.top - TOP_TOLERANCE:.1f}% to {c.top + TOP_TOLERANCE:.1f}%",
                bounds=(c.top - TOP_TOLERANCE, c.top + TOP_TOLERANCE),
                quantity="the % inhibition at which the curve levels off at high concentration, as a plain number",
            ),
            fact("steepness", "Describes the transition correctly (steep vs gradual)", steepness),
        ],
        compounds=[c.name],
    )


def completeness(spec: PlotSpec, rng: random.Random, index: int) -> dict | None:
    want_complete = index % 2 == 0  # alternate, so about half the items have an incomplete curve
    eligible = [
        c for c in spec.compounds if not is_borderline_complete(spec, c) and is_complete(spec, c) == want_complete
    ]
    if not eligible:
        return None
    c = rng.choice(eligible)
    missing = missing_plateaus(spec, c)
    facts = [
        fact(
            "verdict",
            "Gives the correct verdict on whether both plateaus are visible",
            "complete (both plateaus visible)" if missing is None else "incomplete",
        )
    ]
    if missing is not None:
        facts.append(fact("missing_end", "Says which plateau is missing", MISSING_TEXT[missing]))
    return item(
        f"Is the dose-response curve of {c.name} fully defined, with both a bottom and a top plateau visible? "
        "If not, say which plateau is missing.",
        facts,
        compounds=[c.name],
    )


def summary(spec: PlotSpec, rng: random.Random, index: int) -> dict | None:
    scale = UNIT_FACTOR[spec.unit]
    low, high = spec.conc_molar[0] / scale, spec.conc_molar[-1] / scale
    return item(
        "Summarize this experiment: how many compounds are plotted, what range of concentrations was tested, "
        "and what unit is the concentration axis in?",
        [
            fact("count", "States the correct number of compounds", str(len(spec.compounds))),
            fact(
                "range",
                f"States the lowest and highest concentrations, each within a factor of {fmt(CONC_FACTOR)}",
                f"{fmt(low)} to {fmt(high)} {spec.unit}",
                f"lowest {fmt(low / CONC_FACTOR)} to {fmt(low * CONC_FACTOR)}, "
                f"highest {fmt(high / CONC_FACTOR)} to {fmt(high * CONC_FACTOR)} ({spec.unit})",
            ),
            fact("unit", "States the correct concentration unit", spec.unit),
        ],
        compounds=[c.name for c in spec.compounds],
    )


BUILDERS: dict[str, Callable[[PlotSpec, random.Random, int], dict | None]] = {
    "potency_ratio": potency_ratio,
    "ranking": ranking,
    "curve_shape": curve_shape,
    "completeness": completeness,
    "summary": summary,
}


# ------------------------------------------------------------------ assembling the set


def build_type(qtype: str, plot_ids: list[str], image_paths: dict[str, str], seed: int, n: int) -> list[dict]:
    """The first n eligible plots (in a seeded shuffle) turned into items of this type."""
    order = sorted(plot_ids)
    random.Random(f"{seed}:free_text:{qtype}").shuffle(order)
    records: list[dict] = []
    for plot_id in order:
        if len(records) == n:
            break
        spec = sample_spec(seed, plot_id)
        built = BUILDERS[qtype](spec, random.Random(f"{seed}:free_text:{qtype}:{plot_id}"), len(records))
        if built is None:
            continue
        records.append(
            {
                "id": f"ft_{qtype}_{len(records):03d}",
                "task": TASK,
                "image_path": image_paths[plot_id],
                "question": built["question"],
                "metadata": {
                    "plot_id": plot_id,
                    "question_type": qtype,
                    "compounds": built["compounds"],
                    "facts": built["facts"],
                    "hard": spec.hard,
                    "n_compounds": len(spec.compounds),
                },
            }
        )
    if len(records) < n:
        raise RuntimeError(f"only {len(records)} eligible plots for {qtype}, wanted {n}")
    return records


def source_plots(data_root: Path) -> tuple[list[str], dict[str, str]]:
    """Test plot ids and their image paths, from the Task B test file."""
    paths: dict[str, str] = {}
    for line in (data_root / SOURCE).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            paths[r["metadata"]["plot_id"]] = r["image_path"]
    return sorted(paths), paths


def sha256_files(root: Path, names: list[str]) -> str:
    h = hashlib.sha256()
    for name in names:
        h.update((root / name).read_bytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--per-type", type=int, default=PER_TYPE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    plot_ids, image_paths = source_plots(args.data_root)
    records = [r for q in BUILDERS for r in build_type(q, plot_ids, image_paths, args.seed, args.per_type)]
    out = args.data_root / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    manifest = {
        "task": TASK,
        "seed": args.seed,
        "items": len(records),
        "items_by_type": {q: sum(r["metadata"]["question_type"] == q for r in records) for q in BUILDERS},
        "facts": sum(len(r["metadata"]["facts"]) for r in records),
        "facts_by_key": {},
        "source": SOURCE.as_posix(),
        "generator_sha256": sha256_files(Path(__file__).parent, GENERATOR_FILES),
    }
    for r in records:
        for f in r["metadata"]["facts"]:
            key = f"{r['metadata']['question_type']}.{f['key']}"
            manifest["facts_by_key"][key] = manifest["facts_by_key"].get(key, 0) + 1
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("items", "items_by_type", "facts", "facts_by_key")}, indent=2))


if __name__ == "__main__":
    main()
