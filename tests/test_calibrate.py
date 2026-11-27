import json

import pytest

from calibrate import calibrate, cohens_kappa, kappa_interval, load_labels, summarize


def pairs(tt=0, ff=0, tf=0, ft=0):
    """(human, judge) pairs: tt = both yes, ff = both no, tf = human yes / judge no, ft = human no / judge yes."""
    return [(True, True)] * tt + [(False, False)] * ff + [(True, False)] * tf + [(False, True)] * ft


def test_kappa_matches_a_hand_computed_value():
    # n=50, observed 35/50, human yes 25/50, judge yes 30/50 -> chance 0.5 -> kappa (0.7-0.5)/0.5 = 0.4
    assert cohens_kappa(pairs(tt=20, ff=15, tf=5, ft=10)) == pytest.approx(0.4)


def test_kappa_extremes():
    assert cohens_kappa(pairs(tt=10, ff=10)) == pytest.approx(1.0)
    assert cohens_kappa(pairs(tf=10, ft=10)) == pytest.approx(-1.0)
    assert cohens_kappa(pairs(tt=10, ff=10, tf=10, ft=10)) == pytest.approx(0.0)


def test_kappa_is_undefined_when_one_side_never_varies():
    assert cohens_kappa(pairs(tt=10)) is None  # both always yes: chance agreement is total
    assert cohens_kappa([]) is None


def test_always_yes_judge_gets_high_raw_agreement_but_zero_kappa():
    p = pairs(tt=80, tf=0, ft=20)  # humans say yes 80%, judge always yes
    assert summarize(p)["agreement"]["estimate"] == pytest.approx(0.8)
    assert cohens_kappa(p) == pytest.approx(0.0)


def test_kappa_interval_is_seeded_and_brackets_the_estimate():
    p = pairs(tt=20, ff=15, tf=5, ft=10)
    ci = kappa_interval(p)
    assert ci == kappa_interval(p) and ci[0] < 0.4 < ci[1]
    assert kappa_interval(pairs(tt=10)) is None


def judgments(**verdicts):
    return {(i.split("|")[0], i.split("|")[1]): {"verdict": v, "p_yes": 0.9 if v else 0.1} for i, v in verdicts.items()}


def test_calibrate_excludes_unsure_counts_confusion_and_lists_disagreements():
    labels = {("a", "k"): "yes", ("b", "k"): "no", ("c", "k"): "unsure", ("d", "k"): "yes"}
    j = {
        ("a", "k"): {"verdict": True, "p_yes": 0.9},
        ("b", "k"): {"verdict": True, "p_yes": 0.7},
        ("c", "k"): {"verdict": False, "p_yes": 0.2},
        ("d", "k"): {"verdict": True, "p_yes": 0.8},
    }
    r = calibrate(labels, j, {"a": "t1", "b": "t1", "c": "t2", "d": "t2"})
    assert r["overall"]["n"] == 3 and r["unsure_labels_excluded"] == 1
    assert r["overall"]["confusion"] == {
        "human_yes_judge_yes": 2,
        "human_yes_judge_no": 0,
        "human_no_judge_yes": 1,
        "human_no_judge_no": 0,
    }
    assert r["disagreements"] == [{"id": "b", "fact": "t1.k", "human": "no", "judge_p_yes": 0.7}]
    assert set(r["by_fact"]) == {"t1.k", "t2.k"} and r["by_fact"]["t2.k"]["n"] == 1


def test_a_labeled_fact_without_a_judge_verdict_is_an_error_not_a_silent_drop():
    with pytest.raises(ValueError, match="no judge verdict"):
        calibrate({("a", "k"): "yes"}, {}, {"a": "t"})


def test_unexpected_label_values_are_rejected():
    j = {("a", "k"): {"verdict": True, "p_yes": 0.9}}
    with pytest.raises(ValueError, match="unexpected label"):
        calibrate({("a", "k"): "maybe"}, j, {"a": "t"})


def test_load_labels_flattens_the_exported_file(tmp_path):
    f = tmp_path / "labels.json"
    f.write_text(json.dumps({"labels": {"a": {"x": "yes", "y": "no"}}, "n_items": 1}))
    assert load_labels(f) == {("a", "x"): "yes", ("a", "y"): "no"}


def test_the_real_labels_file_covers_exactly_the_calibration_items_and_facts():
    labels = load_labels(__import__("pathlib").Path("results/labels.json"))
    ids = set(json.loads(__import__("pathlib").Path("data/datasets/free_text/calibration_ids.json").read_text())["ids"])
    recs = [json.loads(line) for line in open("data/datasets/free_text/test.jsonl")]
    expected = {(r["id"], f["key"]) for r in recs if r["id"] in ids for f in r["metadata"]["facts"]}
    assert set(labels) == expected and set(labels.values()) <= {"yes", "no", "unsure"}
