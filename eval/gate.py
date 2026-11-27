"""Regression gate: stop a change from quietly making the model worse.

    # once, after a run you accept as the reference (kept in git: small, no raw model outputs)
    uv run python eval/gate.py freeze --run results/base_task_b --name base_task_b

    # after any new run has been scored: is it significantly worse than the reference?
    uv run python eval/gate.py check --run results/new_run --baseline results/baselines/base_task_b.json

    # what CI runs (it has no GPU): do the frozen baselines still match their golden datasets?
    uv run python eval/gate.py verify

`check` compares the SAME items under both models with a paired bootstrap and fails only when a gated metric is
significantly worse: the whole 95% interval of (candidate - baseline) sits below -tolerance. Inference is greedy
and seeded, so re-running an unchanged model gives identical outputs and a difference of exactly zero; a failure
therefore means something real changed. It refuses to compare runs of different datasets or different item sets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from stats import paired_difference

BASELINE_DIR = Path("results/baselines")
FORMAT_VERSION = 1
DECIMALS = 6
# Datasets deliberately kept out of git (third-party labels), each with the command that rebuilds it. While one is
# absent, `verify` checks its baseline against the hash recorded in the committed manifest instead of the file itself.
REGENERABLE = {"data/datasets/ocsr_real/test.jsonl": "make data-real"}
# (mode, field) pairs per task. Strict = exactly the requested output; lenient = unwraps prose and code fences.
GATED = {
    "image_to_smiles": [("strict", "valid"), ("strict", "exact"), ("strict", "tanimoto")],
    "dose_response_qa": [("strict", "correct"), ("lenient", "correct")],
}


@dataclass(frozen=True)
class Comparison:
    metric: str
    baseline: float
    candidate: float
    difference: float
    low: float
    high: float
    n: int
    status: str  # regression | worse (within noise) | same | improved


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metric_columns(rows: list[dict], task: str) -> dict[str, list[float]]:
    """Per-item values of every gated metric, in row order."""
    if task not in GATED:
        raise ValueError(f"no gated metrics defined for task {task!r}")
    columns = {}
    for mode, field in GATED[task]:
        try:
            columns[f"{mode}.{field}"] = [round(float(r[mode][field]), DECIMALS) for r in rows]
        except (KeyError, TypeError) as err:
            raise ValueError(f"per_item rows lack {mode}.{field}: {err!r}") from err
    return columns


# ------------------------------------------------------------------ freeze


def freeze(run_dir: Path, name: str, out_dir: Path = BASELINE_DIR, force: bool = False) -> Path:
    metrics = json.loads((run_dir / "metrics.json").read_text())
    if metrics["coverage"]["partial"]:
        raise ValueError("refusing to freeze a partial run: a baseline must cover the whole dataset")
    if not metrics["dataset"].get("matches_manifest"):
        raise ValueError("refusing to freeze: the dataset file does not match its manifest (is it the golden set?)")
    rows = read_jsonl(run_dir / "per_item.jsonl")
    task = metrics["task"]
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    baseline = {
        "format": FORMAT_VERSION,
        "name": name,
        "task": task,
        "run_name": metrics["run_name"],
        "dataset": {"path": metrics["dataset"]["path"], "sha256": metrics["dataset"]["sha256"]},
        "model": {k: meta.get(k) for k in ("model_id", "model_revision", "dtype", "decoding")},
        "ids": [r["id"] for r in rows],
        "metrics": metric_columns(rows, task),
    }
    path = out_dir / f"{name}.json"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; baselines are the reference, so replacing one needs --force")
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, separators=(",", ":")))
    return path


# ------------------------------------------------------------------ check


def classify(difference: float, low: float, high: float, tolerance: float) -> str:
    if high < -tolerance:
        return "regression"
    if low > tolerance:
        return "improved"
    return "worse (within noise)" if difference < 0 else "same"


def compare(
    candidate_rows: list[dict], candidate_metrics: dict, baseline: dict, tolerance: float = 0.0
) -> list[Comparison]:
    if candidate_metrics["task"] != baseline["task"]:
        raise ValueError(f"task differs: candidate {candidate_metrics['task']!r}, baseline {baseline['task']!r}")
    if candidate_metrics["dataset"]["sha256"] != baseline["dataset"]["sha256"]:
        raise ValueError("the candidate was scored on a different dataset file than the baseline; not comparable")
    by_id = {r["id"]: r for r in candidate_rows}
    if len(by_id) != len(candidate_rows):
        raise ValueError("candidate per_item has duplicate ids")
    if set(by_id) != set(baseline["ids"]):
        missing = len(set(baseline["ids"]) - set(by_id))
        extra = len(set(by_id) - set(baseline["ids"]))
        raise ValueError(f"item sets differ: {missing} baseline items missing, {extra} unexpected in the candidate")
    aligned = [by_id[i] for i in baseline["ids"]]
    candidate = metric_columns(aligned, baseline["task"])
    results = []
    for metric, base_values in baseline["metrics"].items():
        diff = paired_difference(base_values, candidate[metric])
        results.append(
            Comparison(
                metric=metric,
                baseline=sum(base_values) / len(base_values),
                candidate=sum(candidate[metric]) / len(base_values),
                difference=diff.estimate,
                low=diff.low,
                high=diff.high,
                n=diff.n,
                status=classify(diff.estimate, diff.low, diff.high, tolerance),
            )
        )
    return results


def format_comparisons(results: list[Comparison]) -> str:
    lines = [f"{'metric':<22}{'baseline':>9}{'candidate':>10}{'change':>9}  95% interval         n  verdict"]
    for c in results:
        lines.append(
            f"{c.metric:<22}{c.baseline:>9.3f}{c.candidate:>10.3f}{c.difference:>+9.3f}  "
            f"[{c.low:+.3f}, {c.high:+.3f}]  {c.n:>5}  {c.status}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ verify


def manifest_record(dataset: Path) -> dict:
    """The manifest that sits next to a dataset file ({} if there is none)."""
    manifest = dataset.parent / "manifest.json"
    return json.loads(manifest.read_text()) if manifest.exists() else {}


def absent_datasets(baseline_dir: Path = BASELINE_DIR) -> list[str]:
    """Notes for baselines whose dataset is deliberately not in this checkout."""
    notes = []
    for f in sorted(baseline_dir.glob("*.json")) if baseline_dir.exists() else []:
        dataset = json.loads(f.read_text())["dataset"]["path"]
        if dataset in REGENERABLE and not Path(dataset).exists():
            notes.append(
                f"note: {dataset} is not in this checkout (rebuild with `{REGENERABLE[dataset]}`); "
                f"{f.name} was checked against its manifest hash"
            )
    return notes


def verify_baseline(path: Path) -> list[str]:
    """Problems with one frozen baseline file (empty list = fine)."""
    b = json.loads(path.read_text())
    problems = []
    if b.get("format") != FORMAT_VERSION:
        problems.append(f"{path.name}: unknown format {b.get('format')!r}")
        return problems
    n = len(b["ids"])
    if len(set(b["ids"])) != n:
        problems.append(f"{path.name}: duplicate ids")
    for metric, values in b["metrics"].items():
        if len(values) != n:
            problems.append(f"{path.name}: {metric} has {len(values)} values for {n} ids")
    dataset = Path(b["dataset"]["path"])
    if not dataset.exists():
        rebuild = REGENERABLE.get(b["dataset"]["path"])
        if rebuild is None:
            problems.append(f"{path.name}: dataset {dataset} not found")
        else:
            recorded = manifest_record(dataset)
            if recorded.get("jsonl_sha256") != b["dataset"]["sha256"]:
                problems.append(
                    f"{path.name}: {dataset} is not here (rebuild it with `{rebuild}`) and the baseline's hash "
                    "does not match the one in the committed manifest"
                )
            elif "n" in recorded and recorded["n"] != n:
                problems.append(f"{path.name}: the baseline has {n} items but the manifest says {recorded['n']}")
    elif sha256_file(dataset) != b["dataset"]["sha256"]:
        problems.append(
            f"{path.name}: {dataset} has changed since the baseline was frozen (golden set must stay frozen)"
        )
    elif {r["id"] for r in read_jsonl(dataset)} != set(b["ids"]):
        problems.append(f"{path.name}: item ids differ from the dataset's")
    return problems


def verify(baseline_dir: Path = BASELINE_DIR) -> list[str]:
    files = sorted(baseline_dir.glob("*.json")) if baseline_dir.exists() else []
    if not files:
        return [f"no baselines found in {baseline_dir}; the golden sets are unprotected"]
    return [p for f in files for p in verify_baseline(f)]


# ------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("freeze", help="save a scored run as the reference")
    f.add_argument("--run", type=Path, required=True, help="results/<run> folder (needs metrics.json, per_item.jsonl)")
    f.add_argument("--name", required=True)
    f.add_argument("--out-dir", type=Path, default=BASELINE_DIR)
    f.add_argument("--force", action="store_true")
    c = sub.add_parser("check", help="fail if a run is significantly worse than the baseline")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--baseline", type=Path, required=True)
    c.add_argument("--tolerance", type=float, default=0.0, help="drops smaller than this are allowed (0-1 scale)")
    v = sub.add_parser("verify", help="check baselines still match their datasets (what CI runs)")
    v.add_argument("--baseline-dir", type=Path, default=BASELINE_DIR)
    args = parser.parse_args(argv)

    try:
        if args.command == "freeze":
            path = freeze(args.run, args.name, args.out_dir, args.force)
            print(f"froze {args.run} -> {path} ({path.stat().st_size / 1024:.0f} KB)")
            return 0
        if args.command == "verify":
            problems = verify(args.baseline_dir)
            for p in problems:
                print("PROBLEM:", p)
            for note in absent_datasets(args.baseline_dir):
                print(note)
            print("baselines OK" if not problems else f"{len(problems)} problem(s)")
            return 1 if problems else 0
        baseline = json.loads(args.baseline.read_text())
        metrics = json.loads((args.run / "metrics.json").read_text())
        results = compare(read_jsonl(args.run / "per_item.jsonl"), metrics, baseline, args.tolerance)
    except (ValueError, FileExistsError, FileNotFoundError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2
    print(f"candidate {args.run} vs baseline {baseline['name']} ({baseline['task']})")
    print(format_comparisons(results))
    failed = [r.metric for r in results if r.status == "regression"]
    print(f"\nFAIL: significantly worse on {', '.join(failed)}" if failed else "\nPASS: no significant regression")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
