"""Judged free-text score for two models, compared on the same items.

    uv run python eval/judged_score.py --base results/judge_v2_base_free_text \
        --candidate results/judge_v2_main_b_free_text --out results/judged_free_text.json

Input: two folders written by eval/judge.py (judgments.jsonl + run_meta.json).
Two item-level measures (facts inside one item share one answer, so ITEMS are what we resample):
  mean_facts_met  per item, the share of its facts the judge said were met; averaged over items
  all_facts_met   the share of items where every fact was met
plus, per fact type, the plain share of facts met. The comparison is a paired bootstrap over items.

It refuses to compare judgments made with a different judge, instructions or dataset, or over different items,
because then a difference would not mean what it says. The judge is only as trustworthy as eval/calibrate.py
measured (on base-model answers); this file does not change that.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from stats import paired_difference, proportion

SAME_SETTINGS = ("judge_model", "judge_revision", "instructions_sha256")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_run(folder: Path) -> tuple[dict[str, dict[str, bool]], dict]:
    """({item id: {fact key: met}}, run_meta) for one judge run."""
    facts: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in read_jsonl(folder / "judgments.jsonl"):
        if row["key"] in facts[row["id"]]:
            raise ValueError(f"{folder}: duplicate judgment for {row['id']} / {row['key']}")
        facts[row["id"]][row["key"]] = bool(row["verdict"])
    return dict(facts), json.loads((folder / "run_meta.json").read_text())


def check_comparable(base: dict, candidate: dict, base_meta: dict, cand_meta: dict) -> None:
    for key in SAME_SETTINGS:
        if base_meta.get(key) != cand_meta.get(key):
            raise ValueError(f"judge setting differs: {key}; scores from different judges are not comparable")
    if base_meta["dataset"]["sha256"] != cand_meta["dataset"]["sha256"]:
        raise ValueError("the two runs were judged against different dataset files")
    if {i: set(f) for i, f in base.items()} != {i: set(f) for i, f in candidate.items()}:
        raise ValueError("the two runs judged different items or different facts")


def item_values(facts: dict[str, dict[str, bool]], ids: list[str]) -> dict[str, list[float]]:
    return {
        "mean_facts_met": [sum(facts[i].values()) / len(facts[i]) for i in ids],
        "all_facts_met": [float(all(facts[i].values())) for i in ids],
    }


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def compare(base: dict, candidate: dict, type_of: dict[str, str]) -> dict:
    ids = sorted(base)
    base_values, cand_values = item_values(base, ids), item_values(candidate, ids)
    overall = {}
    for name in base_values:
        d = paired_difference(base_values[name], cand_values[name])
        overall[name] = {
            "base": mean(base_values[name]),
            "candidate": mean(cand_values[name]),
            "difference": d.estimate,
            "low": d.low,
            "high": d.high,
            "n_items": d.n,
        }
    by_fact: dict[str, dict[str, list[bool]]] = defaultdict(lambda: {"base": [], "candidate": []})
    for i in ids:
        for key in sorted(base[i]):
            slot = by_fact[f"{type_of[i]}.{key}"]
            slot["base"].append(base[i][key])
            slot["candidate"].append(candidate[i][key])
    per_fact = {}
    for name, slot in sorted(by_fact.items()):
        b, c = proportion(slot["base"]), proportion(slot["candidate"])
        per_fact[name] = {
            "n": b.n,
            "base": {"estimate": b.estimate, "low": b.low, "high": b.high},
            "candidate": {"estimate": c.estimate, "low": c.low, "high": c.high},
        }
    return {"overall": overall, "per_fact": per_fact}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/datasets/free_text/test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("results/judged_free_text.json"))
    args = parser.parse_args()

    base, base_meta = load_run(args.base)
    candidate, cand_meta = load_run(args.candidate)
    check_comparable(base, candidate, base_meta, cand_meta)
    type_of = {r["id"]: r["metadata"]["question_type"] for r in read_jsonl(args.dataset)}
    report = {
        "base": args.base.name,
        "candidate": args.candidate.name,
        "judge": {k: base_meta[k] for k in SAME_SETTINGS},
        "dataset_sha256": base_meta["dataset"]["sha256"],
        **compare(base, candidate, type_of),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    for name, o in report["overall"].items():
        print(
            f"{name:<15} base {o['base']:.3f}  candidate {o['candidate']:.3f}  "
            f"change {o['difference']:+.3f} [{o['low']:+.3f}, {o['high']:+.3f}]  n={o['n_items']} items"
        )
    for name, f in report["per_fact"].items():
        print(
            f"  {name:<34} n={f['n']:<3} base {f['base']['estimate']:.2f} -> candidate {f['candidate']['estimate']:.2f}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
