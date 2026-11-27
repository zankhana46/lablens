"""Score a predictions file against a dataset and write results/<run>/metrics.json.

    uv run python eval/score.py --dataset data/datasets/dose_response/test.jsonl \
        --predictions preds.jsonl --run-name base_model_task_b

predictions.jsonl: one JSON per line, {"id": <dataset id>, "output": <raw model text>}.
The run REFUSES to score if predictions are missing, duplicated or unknown, unless
--allow-partial is given (the report then states the coverage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from report import build_report, score_dataset

DEFAULT_OUT = Path("results")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def manifest_hash(dataset: Path) -> str | None:
    """The hash the dataset's manifest recorded for this file, if there is one."""
    manifest = dataset.parent / "manifest.json"
    if not manifest.exists():
        return None
    m = json.loads(manifest.read_text())
    if dataset.stem in m.get("splits", {}):
        return m["splits"][dataset.stem]["jsonl_sha256"]
    return m.get("jsonl_sha256")


def load_outputs(predictions: list[dict], records: list[dict], allow_partial: bool) -> tuple[list[dict], list[str]]:
    """Align predictions with dataset records; return (records that have a prediction, their outputs)."""
    by_id: dict[str, str] = {}
    for p in predictions:
        if p["id"] in by_id:
            raise ValueError(f"duplicate prediction for id {p['id']}")
        by_id[p["id"]] = p["output"]
    known = {r["id"] for r in records}
    unknown = sorted(set(by_id) - known)
    if unknown:
        raise ValueError(f"{len(unknown)} predictions have ids not in the dataset, e.g. {unknown[:3]}")
    missing = [r["id"] for r in records if r["id"] not in by_id]
    if missing and not allow_partial:
        raise ValueError(
            f"{len(missing)} of {len(records)} items have no prediction, e.g. {missing[:3]}; use --allow-partial"
        )
    kept = [r for r in records if r["id"] in by_id]
    return kept, [by_id[r["id"]] for r in kept]


def run(dataset: Path, predictions: Path, run_name: str, out_dir: Path, allow_partial: bool) -> dict:
    records = read_jsonl(dataset)
    kept, outputs = load_outputs(read_jsonl(predictions), records, allow_partial)
    if not kept:
        raise ValueError("no predictions to score")
    recorded = manifest_hash(dataset)
    actual = sha256_file(dataset)
    report = {
        "run_name": run_name,
        "dataset": {
            "path": dataset.as_posix(),
            "sha256": actual,
            "manifest_sha256": recorded,
            "matches_manifest": None if recorded is None else recorded == actual,
        },
        "coverage": {"scored": len(kept), "dataset_size": len(records), "partial": len(kept) < len(records)},
        **build_report(kept, outputs),
    }
    target = out_dir / run_name
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(json.dumps(report, indent=2))
    strict = score_dataset(kept, outputs, lenient=False)
    lenient = score_dataset(kept, outputs, lenient=True)
    with (target / "per_item.jsonl").open("w") as f:
        for rec, out, s, len_ in zip(kept, outputs, strict, lenient, strict=True):
            f.write(json.dumps({"id": rec["id"], "output": out, "strict": asdict(s), "lenient": asdict(len_)}) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    report = run(args.dataset, args.predictions, args.run_name, args.out_dir, args.allow_partial)
    cov = report["coverage"]
    print(f"{report['run_name']}: scored {cov['scored']}/{cov['dataset_size']} ({report['task']})")
    for mode in ("strict", "lenient"):
        o = report[mode]["overall"]
        key = "exact" if "exact" in o else "correct"
        print(f"  {mode:8s} {key} = {o[key]['estimate']:.3f}  [{o[key]['low']:.3f}, {o[key]['high']:.3f}]")
    print(f"wrote {args.out_dir / args.run_name}/metrics.json and per_item.jsonl")


if __name__ == "__main__":
    main()
