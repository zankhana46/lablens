import json

import pytest

from judged_score import check_comparable, compare, item_values, load_run

META = {"judge_model": "j", "judge_revision": "r", "instructions_sha256": "i", "dataset": {"sha256": "d"}}
TYPES = {"a": "shape", "b": "shape", "c": "rank"}


def write_run(folder, verdicts: dict[tuple[str, str], bool], **meta_changes):
    folder.mkdir()
    rows = [{"id": i, "key": k, "p_yes": 1.0, "verdict": v} for (i, k), v in verdicts.items()]
    (folder / "judgments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "run_meta.json").write_text(json.dumps({**META, **meta_changes}))
    return folder


def test_item_values_are_per_item_shares_not_pooled_facts():
    facts = {"a": {"x": True, "y": False}, "b": {"x": True}}
    v = item_values(facts, ["a", "b"])
    assert v["mean_facts_met"] == [0.5, 1.0]
    assert v["all_facts_met"] == [0.0, 1.0]


def test_compare_reports_the_change_on_the_same_items():
    base = {"a": {"x": False}, "b": {"x": False}, "c": {"x": True, "y": True}}
    cand = {"a": {"x": True}, "b": {"x": True}, "c": {"x": True, "y": True}}
    out = compare(base, cand, TYPES)
    assert out["overall"]["all_facts_met"]["base"] == pytest.approx(1 / 3)
    assert out["overall"]["all_facts_met"]["candidate"] == pytest.approx(1.0)
    assert out["overall"]["all_facts_met"]["difference"] == pytest.approx(2 / 3)
    assert out["overall"]["mean_facts_met"]["n_items"] == 3
    shape = out["per_fact"]["shape.x"]
    assert shape["n"] == 2 and shape["base"]["estimate"] == 0.0 and shape["candidate"]["estimate"] == 1.0
    assert out["per_fact"]["rank.y"]["n"] == 1


def test_identical_runs_show_no_change():
    facts = {"a": {"x": True}, "b": {"x": False}}
    o = compare(facts, facts, TYPES)["overall"]["mean_facts_met"]
    assert o["difference"] == 0 and o["low"] == 0 and o["high"] == 0


def test_load_run_reads_judgments_and_meta(tmp_path):
    folder = write_run(tmp_path / "r", {("a", "x"): True, ("a", "y"): False})
    facts, meta = load_run(folder)
    assert facts == {"a": {"x": True, "y": False}} and meta["judge_model"] == "j"


def test_duplicate_judgments_are_an_error(tmp_path):
    folder = write_run(tmp_path / "r", {("a", "x"): True})
    row = (folder / "judgments.jsonl").read_text()
    (folder / "judgments.jsonl").write_text(row + row)
    with pytest.raises(ValueError, match="duplicate"):
        load_run(folder)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"judge_revision": "other"}, "judge_revision"),
        ({"instructions_sha256": "other"}, "instructions_sha256"),
        ({"dataset": {"sha256": "other"}}, "different dataset"),
    ],
)
def test_runs_from_a_different_judge_or_dataset_are_refused(tmp_path, change, message):
    base_facts, base_meta = load_run(write_run(tmp_path / "b", {("a", "x"): True}))
    cand_facts, cand_meta = load_run(write_run(tmp_path / "c", {("a", "x"): True}, **change))
    with pytest.raises(ValueError, match=message):
        check_comparable(base_facts, cand_facts, base_meta, cand_meta)


def test_runs_over_different_items_are_refused(tmp_path):
    base_facts, base_meta = load_run(write_run(tmp_path / "b", {("a", "x"): True, ("b", "x"): True}))
    cand_facts, cand_meta = load_run(write_run(tmp_path / "c", {("a", "x"): True}))
    with pytest.raises(ValueError, match="different items"):
        check_comparable(base_facts, cand_facts, base_meta, cand_meta)
