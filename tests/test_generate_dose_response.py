import json
from collections import Counter

from dose_response_spec import sample_spec
from dose_response_truth import most_potent
from generate_dose_response import (
    QUESTIONS_PER_PLOT,
    build,
    make_plot_examples,
    pick_questions,
    question_text,
    truth_for,
    write_dataset,
)

SEED = 42


def test_questions_are_deterministic_distinct_and_valid():
    for i in range(300):
        spec = sample_spec(SEED, f"p{i}")
        picked = pick_questions(spec, SEED)
        assert picked == pick_questions(spec, SEED)
        assert len(picked) == QUESTIONS_PER_PLOT
        assert len({(t, c.name if c else None) for t, c in picked}) == QUESTIONS_PER_PLOT
        for qtype, compound in picked:
            assert (compound is None) == (qtype == "most_potent")
            if qtype == "most_potent":
                assert most_potent(spec) is not None  # never ask when ambiguous or single


def test_question_mix_matches_design():
    types = Counter()
    for i in range(1500):
        spec = sample_spec(SEED, f"p{i}")
        for qtype, _ in pick_questions(spec, SEED):
            types[qtype] += 1
    n = sum(types.values())
    assert 0.33 < types["ic50"] / n < 0.47
    assert types["most_potent"] > 0.1 * n


def test_records_are_well_formed_and_answers_parse(tmp_path):
    records = make_plot_examples("train_00001", "train", SEED, tmp_path / "images", tmp_path, rank=1)
    assert len(records) == QUESTIONS_PER_PLOT
    assert len({r["image_path"] for r in records}) == 1  # one shared image
    assert (tmp_path / records[0]["image_path"]).exists()
    for r in records:
        assert r["task"] == "dose_response_qa" and r["metadata"]["train_rank"] == 1
        assert json.loads(r["answer"]) == r["metadata"]["truth"]
        assert r["question"].startswith("Task: dose_response_qa.")
        name = r["metadata"]["compound"]
        if name:
            assert name in r["question"]


def test_question_text_names_the_compound():
    spec = sample_spec(SEED, "p1")
    assert spec.compounds[0].name in question_text("ic50", spec.compounds[0])


def test_unanswerable_share_of_ic50_questions_is_small_but_present():
    total = unanswerable = 0
    for i in range(1500):
        spec = sample_spec(SEED, f"p{i}")
        for qtype, compound in pick_questions(spec, SEED):
            if qtype == "ic50":
                total += 1
                unanswerable += truth_for(spec, qtype, compound)["status"] == "cannot_determine"
    assert 0.04 < unanswerable / total < 0.15


def test_build_and_manifest(tmp_path):
    sizes = {"train": 4, "val": 2, "test": 2}
    records = build(sizes, SEED, tmp_path / "images", tmp_path, workers=1)
    assert {s: len(r) for s, r in records.items()} == {"train": 8, "val": 4, "test": 4}
    ids = [r["id"] for rs in records.values() for r in rs]
    assert len(set(ids)) == len(ids)
    assert [r["metadata"]["train_rank"] for r in records["train"][::2]] == [0, 1, 2, 3]
    assert all(r["metadata"]["train_rank"] is None for r in records["test"])
    write_dataset(records, tmp_path / "datasets", tmp_path, SEED)
    manifest = json.loads((tmp_path / "datasets" / "manifest.json").read_text())
    assert manifest["splits"]["train"]["n_plots"] == 4 and manifest["splits"]["test"]["n_examples"] == 4
