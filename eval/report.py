"""Aggregate per-item scores into a metrics report (pure functions, JSON-ready dicts).

Rules: format failures count as wrong (never dropped from the denominator); every rate
carries a Wilson interval and every mean a bootstrap interval; slices with fewer than
SMALL_N items are flagged so a wide interval is not mistaken for a solid number.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence

from rdkit import Chem

from metrics import AnswerScore, SmilesScore, score_answer, score_smiles
from stats import Interval, bootstrap_interval, proportion

SMALL_N = 30
TASK_A = "image_to_smiles"
TASK_B = "dose_response_qa"
HEAVY_ATOM_BINS = [(0, 15, "<=15"), (16, 25, "16-25"), (26, 35, "26-35"), (36, 40, "36-40"), (41, 10**6, ">40")]


def iv(i: Interval) -> dict:
    """Interval -> JSON-safe dict (NaN becomes null)."""

    def clean(x: float) -> float | None:
        return None if math.isnan(x) else round(x, 6)

    return {"estimate": clean(i.estimate), "low": clean(i.low), "high": clean(i.high), "n": i.n}


# ------------------------------------------------------------------ scoring a whole dataset


def score_dataset(records: Sequence[dict], outputs: Sequence[str], lenient: bool) -> list:
    """Score every record against its output; the lists must be aligned."""
    if len(records) != len(outputs):
        raise ValueError("records and outputs must have the same length")
    scored = []
    for rec, out in zip(records, outputs, strict=True):
        if rec["task"] == TASK_A:
            scored.append(score_smiles(out, rec["answer"], lenient))
        elif rec["task"] == TASK_B:
            m = rec["metadata"]
            scored.append(score_answer(out, m["question_type"], m["truth"], m["compound"], lenient))
        else:
            raise ValueError(f"unknown task: {rec['task']}")
    return scored


# ------------------------------------------------------------------ slicing


def _heavy_atoms(rec: dict) -> int:
    n = rec["metadata"].get("heavy_atoms")
    return n if n is not None else Chem.MolFromSmiles(rec["answer"]).GetNumHeavyAtoms()


def slice_keys(rec: dict) -> dict[str, str]:
    """The slice values this record belongs to, as {slice name: value}."""
    m = rec["metadata"]
    if rec["task"] == TASK_A:
        n = _heavy_atoms(rec)
        keys = {"heavy_atoms": next(label for lo, hi, label in HEAVY_ATOM_BINS if lo <= n <= hi)}
        if "style" in m:
            s = m["style"]
            keys |= {
                "black_white": str(s["black_white"]),
                "rotated": str(s["rotate"] > 0),
                "jpeg": str(s["jpeg_quality"] is not None),
            }
        if m.get("dataset") == "real":
            keys |= {"subset": m["subset"], "in_scope": str(m["in_scope"])}
        return keys
    return {
        "question_type": m["question_type"],
        "hard": str(m["hard"]),
        "n_compounds": str(m["n_compounds"]),
        "unit": m["spec"]["unit"],
        "error_bars": m["spec"]["error_bars"],
    }


def _slices(records: Sequence[dict], scores: Sequence, summarize: Callable[[list], dict]) -> dict:
    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, rec in enumerate(records):
        for name, value in slice_keys(rec).items():
            groups[name][value].append(i)
    out: dict[str, dict] = {}
    for name, values in groups.items():
        out[name] = {}
        for value, idx in sorted(values.items()):
            block = summarize([scores[i] for i in idx])
            block["small_n"] = len(idx) < SMALL_N
            out[name][value] = block
    return out


# ------------------------------------------------------------------ Task A


def summarize_a(scores: Sequence[SmilesScore]) -> dict:
    return {
        "n": len(scores),
        "format_ok": iv(proportion([s.format_ok for s in scores])),
        "valid": iv(proportion([s.valid for s in scores])),
        "exact": iv(proportion([s.exact for s in scores])),
        "exact_no_stereo": iv(proportion([s.exact_no_stereo for s in scores])),
        "tanimoto": iv(bootstrap_interval([s.tanimoto for s in scores])),
    }


def report_task_a(records: Sequence[dict], scores: Sequence[SmilesScore]) -> dict:
    return {"overall": summarize_a(scores), "slices": _slices(records, scores, summarize_a)}


# ------------------------------------------------------------------ Task B


def _light_b(scores: Sequence[AnswerScore]) -> dict:
    return {
        "n": len(scores),
        "format_ok": iv(proportion([s.format_ok for s in scores])),
        "correct": iv(proportion([s.correct for s in scores])),
    }


def _abstention(scores: Sequence[AnswerScore]) -> dict:
    readable = [s for s in scores if s.gold_answerable is True]
    unreadable = [s for s in scores if s.gold_answerable is False]
    errors = [s.log_error for s in scores if s.log_error is not None]
    return {
        "n_readable": len(readable),
        "n_unreadable": len(unreadable),
        # gave up although the IC50 was readable
        "over_abstention": iv(proportion([s.abstained is True for s in readable])),
        # guessed a number although the IC50 was not readable
        "under_abstention": iv(proportion([s.abstained is False for s in unreadable])),
        "log_error_mean": iv(bootstrap_interval(errors)),
        "log_error_median": round(statistics.median(errors), 6) if errors else None,
    }


def report_task_b(records: Sequence[dict], scores: Sequence[AnswerScore]) -> dict:
    by_type: dict[str, list[AnswerScore]] = defaultdict(list)
    for rec, s in zip(records, scores, strict=True):
        by_type[rec["metadata"]["question_type"]].append(s)
    type_rates = [sum(s.correct for s in v) / len(v) for v in by_type.values()]
    return {
        "overall": {
            **_light_b(scores),
            "correct_macro_by_type": round(sum(type_rates) / len(type_rates), 6) if type_rates else None,
        },
        "by_type": {t: _light_b(v) for t, v in sorted(by_type.items())},
        "ic50_abstention": _abstention(by_type.get("ic50", [])),
        "slices": _slices(records, scores, _light_b),
    }


def build_report(records: Sequence[dict], outputs: Sequence[str]) -> dict:
    """Strict and lenient reports for one dataset (all records must share one task)."""
    tasks = {r["task"] for r in records}
    if len(tasks) != 1:
        raise ValueError(f"dataset mixes tasks: {sorted(tasks)}")
    task = tasks.pop()
    out = {"task": task, "n": len(records)}
    for mode, lenient in (("strict", False), ("lenient", True)):
        scores = score_dataset(records, outputs, lenient)
        out[mode] = report_task_a(records, scores) if task == TASK_A else report_task_b(records, scores)
    return out
