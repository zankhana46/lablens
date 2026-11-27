import hashlib
import json
import random
from pathlib import Path

import pytest

from gate import FORMAT_VERSION, absent_datasets, classify, compare, freeze, main, metric_columns, verify

N = 200


def make_dataset(tmp_path: Path, n: int = N) -> Path:
    path = tmp_path / "data" / "test.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"id": f"i{k}"}) + "\n" for k in range(n)))
    return path


def make_run(tmp_path: Path, name: str, flags: list[bool], dataset: Path, partial=False, matches=True) -> Path:
    run = tmp_path / "results" / name
    run.mkdir(parents=True)
    rows = [
        {"id": f"i{k}", "strict": {"correct": f}, "lenient": {"correct": f or k % 7 == 0}} for k, f in enumerate(flags)
    ]
    (run / "per_item.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    metrics = {
        "task": "dose_response_qa",
        "run_name": name,
        "dataset": {"path": str(dataset), "sha256": sha, "matches_manifest": matches},
        "coverage": {"partial": partial, "scored": len(flags)},
    }
    (run / "metrics.json").write_text(json.dumps(metrics))
    return run


def flags(rate: float, seed: int = 1, n: int = N) -> list[bool]:
    rng = random.Random(seed)
    return [rng.random() < rate for _ in range(n)]


def baseline_from(tmp_path, base_flags=None):
    ds = make_dataset(tmp_path)
    run = make_run(tmp_path, "base", base_flags or flags(0.7), ds)
    path = freeze(run, "base", tmp_path / "baselines")
    return ds, json.loads(path.read_text())


def candidate(tmp_path, ds, cand_flags, name="cand"):
    run = make_run(tmp_path, name, cand_flags, ds)
    rows = [json.loads(line) for line in (run / "per_item.jsonl").read_text().splitlines()]
    return rows, json.loads((run / "metrics.json").read_text())


def test_freeze_stores_ids_dataset_hash_and_per_item_metrics(tmp_path):
    ds, b = baseline_from(tmp_path)
    assert b["format"] == FORMAT_VERSION and b["task"] == "dose_response_qa" and len(b["ids"]) == N
    assert set(b["metrics"]) == {"strict.correct", "lenient.correct"} and len(b["metrics"]["strict.correct"]) == N
    assert b["dataset"]["sha256"] == hashlib.sha256(ds.read_bytes()).hexdigest()


def test_freeze_will_not_silently_replace_a_baseline(tmp_path):
    ds = make_dataset(tmp_path)
    run = make_run(tmp_path, "base", flags(0.7), ds)
    freeze(run, "base", tmp_path / "b")
    with pytest.raises(FileExistsError, match="--force"):
        freeze(run, "base", tmp_path / "b")
    freeze(run, "base", tmp_path / "b", force=True)


def test_freeze_refuses_partial_runs_and_datasets_that_are_not_the_golden_file(tmp_path):
    ds = make_dataset(tmp_path)
    with pytest.raises(ValueError, match="partial"):
        freeze(make_run(tmp_path, "p", flags(0.7), ds, partial=True), "p", tmp_path / "b")
    with pytest.raises(ValueError, match="manifest"):
        freeze(make_run(tmp_path, "m", flags(0.7), ds, matches=False), "m", tmp_path / "b")


def test_an_unchanged_model_shows_zero_difference_and_passes(tmp_path):
    base = flags(0.7)
    ds, b = baseline_from(tmp_path, base)
    rows, metrics = candidate(tmp_path, ds, base)
    results = compare(rows, metrics, b)
    assert all(r.difference == 0 and r.status == "same" for r in results)


def test_a_large_drop_is_a_regression(tmp_path):
    ds, b = baseline_from(tmp_path, flags(0.8))
    rows, metrics = candidate(tmp_path, ds, flags(0.5, seed=2))
    strict = next(r for r in compare(rows, metrics, b) if r.metric == "strict.correct")
    assert strict.status == "regression" and strict.high < 0


def test_a_tiny_drop_inside_the_noise_is_not_a_regression(tmp_path):
    base = flags(0.7)
    worse = list(base)
    flipped = [k for k, f in enumerate(base) if f][:2]  # two items go from right to wrong
    for k in flipped:
        worse[k] = False
    ds, b = baseline_from(tmp_path, base)
    rows, metrics = candidate(tmp_path, ds, worse)
    strict = next(r for r in compare(rows, metrics, b) if r.metric == "strict.correct")
    assert strict.difference == pytest.approx(-2 / N) and strict.status == "worse (within noise)"


def test_a_clear_gain_is_reported_as_improved(tmp_path):
    ds, b = baseline_from(tmp_path, flags(0.5))
    rows, metrics = candidate(tmp_path, ds, flags(0.85, seed=3))
    assert next(r for r in compare(rows, metrics, b) if r.metric == "strict.correct").status == "improved"


def test_tolerance_lets_a_small_but_significant_drop_through():
    assert classify(-0.05, -0.08, -0.02, tolerance=0.0) == "regression"
    assert classify(-0.05, -0.08, -0.02, tolerance=0.03) == "worse (within noise)"
    assert classify(0.0, -0.01, 0.01, 0.0) == "same"


def test_row_order_in_the_candidate_does_not_matter(tmp_path):
    base = flags(0.7)
    ds, b = baseline_from(tmp_path, base)
    rows, metrics = candidate(tmp_path, ds, base)
    random.Random(0).shuffle(rows)
    assert all(r.difference == 0 for r in compare(rows, metrics, b))


def test_incomparable_runs_are_refused_not_scored(tmp_path):
    ds, b = baseline_from(tmp_path)
    rows, metrics = candidate(tmp_path, ds, flags(0.7))
    with pytest.raises(ValueError, match="different dataset"):
        compare(rows, {**metrics, "dataset": {**metrics["dataset"], "sha256": "x"}}, b)
    with pytest.raises(ValueError, match="task differs"):
        compare(rows, {**metrics, "task": "image_to_smiles"}, b)
    with pytest.raises(ValueError, match="item sets differ"):
        compare(rows[:-1], metrics, b)
    with pytest.raises(ValueError, match="duplicate"):
        compare(rows + [rows[0]], metrics, b)


def test_task_a_gates_validity_exactness_and_similarity():
    rows = [{"id": "a", "strict": {"valid": True, "exact": False, "tanimoto": 0.1234567891}}]
    cols = metric_columns(rows, "image_to_smiles")
    assert cols == {"strict.valid": [1.0], "strict.exact": [0.0], "strict.tanimoto": [0.123457]}
    with pytest.raises(ValueError, match="lack"):
        metric_columns([{"id": "a", "strict": {}}], "image_to_smiles")
    with pytest.raises(ValueError, match="no gated metrics"):
        metric_columns([], "nonsense")


def test_verify_passes_when_everything_matches_and_catches_a_changed_golden_set(tmp_path):
    ds, _ = baseline_from(tmp_path)
    assert verify(tmp_path / "baselines") == []
    ds.write_text(ds.read_text() + json.dumps({"id": "extra"}) + "\n")  # someone edits the golden set
    problems = verify(tmp_path / "baselines")
    assert len(problems) == 1 and "has changed" in problems[0]


def test_verify_flags_missing_baselines_and_malformed_files(tmp_path):
    assert "unprotected" in verify(tmp_path / "nowhere")[0]
    ds, _ = baseline_from(tmp_path)
    path = tmp_path / "baselines" / "base.json"
    b = json.loads(path.read_text())
    b["metrics"]["strict.correct"] = b["metrics"]["strict.correct"][:-1]
    path.write_text(json.dumps(b))
    assert any("values for" in p for p in verify(tmp_path / "baselines"))


def test_command_line_exit_codes(tmp_path, capsys):
    base = flags(0.8)
    ds, _ = baseline_from(tmp_path, base)
    bpath = str(tmp_path / "baselines" / "base.json")
    good = make_run(tmp_path, "good", base, ds)
    bad = make_run(tmp_path, "bad", flags(0.4, seed=5), ds)
    assert main(["check", "--run", str(good), "--baseline", bpath]) == 0
    assert "PASS" in capsys.readouterr().out
    assert main(["check", "--run", str(bad), "--baseline", bpath]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert main(["check", "--run", str(tmp_path / "missing"), "--baseline", bpath]) == 2
    assert main(["verify", "--baseline-dir", str(tmp_path / "baselines")]) == 0


def test_the_committed_baselines_still_match_their_golden_datasets():
    assert verify(Path("results/baselines")) == []


# ---------------------------------------------------------------- datasets kept out of git


def absent_dataset(tmp_path, monkeypatch, manifest: dict | None):
    """A baseline whose dataset file is absent but declared regenerable, with an optional manifest beside it."""
    ds, _ = baseline_from(tmp_path)
    baseline = json.loads((tmp_path / "baselines" / "base.json").read_text())
    ds.unlink()
    if manifest is not None:
        (ds.parent / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr("gate.REGENERABLE", {str(ds): "make data-real"})
    return ds, baseline


def test_an_absent_regenerable_dataset_is_checked_against_the_committed_manifest(tmp_path, monkeypatch):
    _, baseline = absent_dataset(tmp_path, monkeypatch, None)
    (tmp_path / "data" / "manifest.json").write_text(
        json.dumps({"jsonl_sha256": baseline["dataset"]["sha256"], "n": len(baseline["ids"])})
    )
    assert verify(tmp_path / "baselines") == []
    assert "rebuild with `make data-real`" in absent_datasets(tmp_path / "baselines")[0]


def test_an_absent_regenerable_dataset_with_the_wrong_hash_is_still_a_problem(tmp_path, monkeypatch):
    absent_dataset(tmp_path, monkeypatch, {"jsonl_sha256": "0" * 64})
    (problem,) = verify(tmp_path / "baselines")
    assert "hash does not match" in problem and "make data-real" in problem


def test_an_absent_regenerable_dataset_with_no_manifest_is_a_problem(tmp_path, monkeypatch):
    absent_dataset(tmp_path, monkeypatch, None)
    assert "hash does not match" in verify(tmp_path / "baselines")[0]


def test_a_manifest_with_a_different_item_count_is_a_problem(tmp_path, monkeypatch):
    _, baseline = absent_dataset(tmp_path, monkeypatch, None)
    (tmp_path / "data" / "manifest.json").write_text(
        json.dumps({"jsonl_sha256": baseline["dataset"]["sha256"], "n": 5})
    )
    assert "manifest says 5" in verify(tmp_path / "baselines")[0]


def test_a_missing_dataset_that_is_not_regenerable_is_still_an_error(tmp_path, monkeypatch):
    ds, _ = baseline_from(tmp_path)
    ds.unlink()
    monkeypatch.setattr("gate.REGENERABLE", {})
    assert "not found" in verify(tmp_path / "baselines")[0]


def test_a_present_dataset_is_still_fully_checked_even_if_regenerable(tmp_path, monkeypatch):
    ds, _ = baseline_from(tmp_path)
    monkeypatch.setattr("gate.REGENERABLE", {str(ds): "make data-real"})
    assert verify(tmp_path / "baselines") == [] and absent_datasets(tmp_path / "baselines") == []
    ds.write_text(ds.read_text() + json.dumps({"id": "extra"}) + "\n")
    assert "has changed" in verify(tmp_path / "baselines")[0]
