import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from score import load_outputs, manifest_hash, run


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def records(n=3):
    truth = {"status": "ok", "compound": "A", "complete": True}
    return [
        {
            "id": f"r{i}",
            "task": "dose_response_qa",
            "answer": json.dumps(truth),
            "metadata": {
                "question_type": "complete",
                "truth": truth,
                "compound": "A",
                "hard": False,
                "n_compounds": 1,
                "spec": {"unit": "uM", "error_bars": "sd"},
            },
        }
        for i in range(n)
    ]


def preds(recs):
    return [{"id": r["id"], "output": r["answer"]} for r in recs]


def test_run_writes_metrics_and_per_item_files(tmp_path):
    recs = records()
    ds = write_jsonl(tmp_path / "test.jsonl", recs)
    pr = write_jsonl(tmp_path / "preds.jsonl", preds(recs))
    report = run(ds, pr, "demo", tmp_path / "results", allow_partial=False)
    metrics = json.loads((tmp_path / "results/demo/metrics.json").read_text())
    assert metrics["strict"]["overall"]["correct"]["estimate"] == 1.0 and metrics["coverage"]["partial"] is False
    assert report["dataset"]["sha256"] == metrics["dataset"]["sha256"]
    lines = (tmp_path / "results/demo/per_item.jsonl").read_text().splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["strict"]["correct"] is True


def test_missing_predictions_are_refused_unless_partial_is_allowed():
    recs = records()
    with pytest.raises(ValueError, match="no prediction"):
        load_outputs(preds(recs)[:2], recs, allow_partial=False)
    kept, outputs = load_outputs(preds(recs)[:2], recs, allow_partial=True)
    assert [r["id"] for r in kept] == ["r0", "r1"] and len(outputs) == 2


def test_duplicate_and_unknown_ids_are_always_refused():
    recs = records()
    with pytest.raises(ValueError, match="duplicate"):
        load_outputs(preds(recs) + preds(recs)[:1], recs, allow_partial=True)
    with pytest.raises(ValueError, match="not in the dataset"):
        load_outputs([*preds(recs), {"id": "ghost", "output": "x"}], recs, allow_partial=True)


def test_partial_run_states_its_coverage(tmp_path):
    recs = records()
    ds = write_jsonl(tmp_path / "test.jsonl", recs)
    pr = write_jsonl(tmp_path / "preds.jsonl", preds(recs)[:2])
    report = run(ds, pr, "partial", tmp_path / "results", allow_partial=True)
    assert report["coverage"] == {"scored": 2, "dataset_size": 3, "partial": True}


def test_empty_predictions_are_an_error(tmp_path):
    ds = write_jsonl(tmp_path / "test.jsonl", records())
    pr = write_jsonl(tmp_path / "preds.jsonl", [])
    with pytest.raises(ValueError, match="no predictions"):
        run(ds, pr, "empty", tmp_path / "results", allow_partial=True)


def test_manifest_hash_is_checked_against_the_file(tmp_path):
    recs = records()
    ds = write_jsonl(tmp_path / "test.jsonl", recs)
    pr = write_jsonl(tmp_path / "preds.jsonl", preds(recs))
    assert run(ds, pr, "no_manifest", tmp_path / "r1", False)["dataset"]["matches_manifest"] is None
    good = run(ds, pr, "x", tmp_path / "r2", False)["dataset"]["sha256"]
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": {"test": {"jsonl_sha256": good}}}))
    assert run(ds, pr, "ok", tmp_path / "r3", False)["dataset"]["matches_manifest"] is True
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": {"test": {"jsonl_sha256": "0" * 64}}}))
    assert run(ds, pr, "bad", tmp_path / "r4", False)["dataset"]["matches_manifest"] is False
    (tmp_path / "manifest.json").write_text(json.dumps({"jsonl_sha256": good}))  # top-level layout (ocsr_real)
    assert manifest_hash(ds) == good


@pytest.mark.parametrize(
    "dataset, key",
    [
        ("data/datasets/dose_response/test.jsonl", "correct"),
        ("data/datasets/ocsr/test.jsonl", "exact"),
        ("data/datasets/ocsr_real/test.jsonl", "exact"),
    ],
)
def test_perfect_predictor_scores_one_on_every_real_test_set(tmp_path, dataset, key):
    path = Path(dataset)
    if not path.exists():
        pytest.skip("dataset not generated")
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    pr = write_jsonl(tmp_path / "preds.jsonl", preds(recs))
    report = run(path, pr, "perfect", tmp_path / "results", allow_partial=False)
    for mode in ("strict", "lenient"):
        assert report[mode]["overall"][key]["estimate"] == 1.0
    assert report["dataset"]["matches_manifest"] is True


def test_command_line_runs_in_a_clean_process(tmp_path):
    """pytest configures sys.path itself; a real `python eval/score.py` must work without that."""
    recs = records()
    ds = write_jsonl(tmp_path / "test.jsonl", recs)
    pr = write_jsonl(tmp_path / "preds.jsonl", preds(recs))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    cmd = [sys.executable, "eval/score.py", "--dataset", str(ds), "--predictions", str(pr)]
    done = subprocess.run(
        [*cmd, "--run-name", "cli", "--out-dir", str(tmp_path / "out")], capture_output=True, text=True, env=env
    )
    assert done.returncode == 0, done.stderr
    assert "scored 3/3" in done.stdout and (tmp_path / "out/cli/metrics.json").exists()
