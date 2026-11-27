"""How far can the judge be trusted? Compare its verdicts with the human labels.

    uv run python eval/calibrate.py --labels results/labels.json \
        --judgments results/judge_base_free_text/judgments.jsonl

Reports, over facts the human labeled yes or no (unsure labels are counted but left out):
  agreement      share of facts where judge and human match (Wilson interval)
  kappa          agreement corrected for chance (0 = no better than chance, 1 = perfect); bootstrap interval.
                 Undefined (None) when either side gave one answer throughout, because chance agreement is then
                 total. Kappa on a handful of facts is unstable, so n is always shown.
  confusion      judge yes/no against human yes/no (the human label is the reference)
  by fact type   the same, per rubric fact, because errors are rarely evenly spread
  disagreements  every item where they differ, to read and learn from
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from stats import DEFAULT_RESAMPLES, DEFAULT_SEED, wilson_interval

Pair = tuple[bool, bool]  # (human, judge)


def load_labels(path: Path) -> dict[tuple[str, str], str]:
    raw = json.loads(path.read_text())["labels"]
    return {(i, k): v for i, facts in raw.items() for k, v in facts.items()}


def load_judgments(path: Path) -> dict[tuple[str, str], dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["id"], r["key"]): r for r in rows}


def cohens_kappa(pairs: Sequence[Pair]) -> float | None:
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(h == j for h, j in pairs) / n
    h_yes = sum(h for h, _ in pairs) / n
    j_yes = sum(j for _, j in pairs) / n
    chance = h_yes * j_yes + (1 - h_yes) * (1 - j_yes)
    if chance >= 1.0:
        return None
    return (observed - chance) / (1 - chance)


def kappa_interval(
    pairs: Sequence[Pair], resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED
) -> tuple[float, float] | None:
    """Percentile bootstrap over facts. Resamples where kappa is undefined are skipped; None if too few remain."""
    if not pairs:
        return None
    rng = np.random.default_rng(seed)
    arr = np.array(pairs, dtype=bool)
    values = []
    for _ in range(resamples):
        sample = arr[rng.integers(0, len(arr), len(arr))]
        k = cohens_kappa([(bool(h), bool(j)) for h, j in sample])
        if k is not None:
            values.append(k)
    if len(values) < resamples // 2:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def summarize(pairs: Sequence[Pair]) -> dict:
    n = len(pairs)
    agree = wilson_interval(sum(h == j for h, j in pairs), n) if n else None
    kappa = cohens_kappa(pairs)
    ci = kappa_interval(pairs)
    return {
        "n": n,
        "agreement": None if agree is None else {"estimate": agree.estimate, "low": agree.low, "high": agree.high},
        "kappa": kappa,
        "kappa_ci": None if ci is None else {"low": ci[0], "high": ci[1]},
        "confusion": {
            "human_yes_judge_yes": sum(h and j for h, j in pairs),
            "human_yes_judge_no": sum(h and not j for h, j in pairs),
            "human_no_judge_yes": sum(not h and j for h, j in pairs),
            "human_no_judge_no": sum(not h and not j for h, j in pairs),
        },
        "human_yes_rate": sum(h for h, _ in pairs) / n if n else None,
        "judge_yes_rate": sum(j for _, j in pairs) / n if n else None,
    }


def calibrate(
    labels: dict[tuple[str, str], str], judgments: dict[tuple[str, str], dict], type_of: dict[str, str]
) -> dict:
    """Pair human labels with judge verdicts. Missing judge verdicts are an error, not a silent drop."""
    missing = [k for k in labels if k not in judgments]
    if missing:
        raise ValueError(f"{len(missing)} labeled facts have no judge verdict, e.g. {missing[:3]}")
    bad = sorted({v for v in labels.values() if v not in {"yes", "no", "unsure"}})
    if bad:
        raise ValueError(f"unexpected label values: {bad}")
    pairs: list[Pair] = []
    by_key: dict[str, list[Pair]] = defaultdict(list)
    disagreements = []
    unsure = 0
    for (item, key), label in sorted(labels.items()):
        if label == "unsure":
            unsure += 1
            continue
        human, judge = label == "yes", bool(judgments[(item, key)]["verdict"])
        pairs.append((human, judge))
        by_key[f"{type_of[item]}.{key}"].append((human, judge))
        if human != judge:
            disagreements.append(
                {
                    "id": item,
                    "fact": f"{type_of[item]}.{key}",
                    "human": label,
                    "judge_p_yes": judgments[(item, key)]["p_yes"],
                }
            )
    return {
        "overall": summarize(pairs),
        "by_fact": {k: summarize(v) for k, v in sorted(by_key.items())},
        "unsure_labels_excluded": unsure,
        "disagreements": disagreements,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=Path("results/labels.json"))
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/free_text/test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/calibration/agreement.json"))
    args = parser.parse_args()

    records = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    type_of = {r["id"]: r["metadata"]["question_type"] for r in records}
    report = calibrate(load_labels(args.labels), load_judgments(args.judgments), type_of)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))

    o = report["overall"]
    a, ci = o["agreement"], o["kappa_ci"]
    print(f"facts compared: {o['n']} (unsure excluded: {report['unsure_labels_excluded']})")
    print(f"agreement {a['estimate']:.3f}  [{a['low']:.3f}, {a['high']:.3f}]")
    kappa = "undefined" if o["kappa"] is None else f"{o['kappa']:.3f}"
    print(f"kappa     {kappa}" + ("" if ci is None else f"  [{ci['low']:.3f}, {ci['high']:.3f}]"))
    for k, s in report["by_fact"].items():
        ag = s["agreement"]
        rates = f"judge yes {s['judge_yes_rate']:.2f}, human yes {s['human_yes_rate']:.2f}"
        print(f"  {k:<28} n={s['n']:<3} agreement {ag['estimate']:.2f}  ({rates})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
