import json
from pathlib import Path

import pytest

from metrics import ic50_log_error, score_answer, score_smiles

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
SALICYLIC = "O=C(O)c1ccccc1O"
L_ALA, D_ALA = "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"


# ---------------------------------------------------------------- Task A


def test_perfect_smiles_scores_everything():
    s = score_smiles(ASPIRIN, ASPIRIN, lenient=False)
    assert (s.format_ok, s.valid, s.exact, s.exact_no_stereo) == (True, True, True, True)
    assert s.tanimoto == pytest.approx(1.0)


def test_a_different_but_equivalent_spelling_is_an_exact_match():
    assert score_smiles("OC(=O)C", "CC(=O)O", lenient=False).exact


def test_wrong_stereo_is_exact_false_but_no_stereo_true():
    s = score_smiles(D_ALA, L_ALA, lenient=False)
    assert s.valid and not s.exact and s.exact_no_stereo


def test_wrong_molecule_gets_partial_similarity_credit():
    s = score_smiles(SALICYLIC, ASPIRIN, lenient=False)
    assert s.valid and not s.exact and not s.exact_no_stereo
    assert 0.0 < s.tanimoto < 1.0


def test_invalid_smiles_is_not_valid_and_scores_zero():
    s = score_smiles("C1CC(", ASPIRIN, lenient=False)
    assert s.format_ok and not s.valid and not s.exact and s.tanimoto == 0.0


def test_chatty_output_fails_strict_but_is_rescued_by_lenient():
    text = f"The SMILES is {ASPIRIN}."
    strict, lenient = score_smiles(text, ASPIRIN, False), score_smiles(text, ASPIRIN, True)
    assert not strict.format_ok and not strict.exact and strict.tanimoto == 0.0
    assert lenient.format_ok and lenient.exact


def test_unparseable_gold_is_an_error_not_a_zero():
    with pytest.raises(ValueError):
        score_smiles("CCO", "not_a_smiles", lenient=False)


# ---------------------------------------------------------------- Task B


def ic50(value, unit, compound="A", status="ok"):
    return json.dumps({"status": status, "compound": compound, "ic50": value, "unit": unit})


GOLD_IC50 = {"status": "ok", "compound": "A", "ic50": 0.1, "unit": "uM"}
GOLD_CANNOT = {"status": "cannot_determine", "compound": "A", "ic50": None, "unit": None}


def score_ic50(output, gold=GOLD_IC50, lenient=False):
    return score_answer(output, "ic50", gold, "A", lenient)


def test_ic50_unit_conversion_makes_equivalent_values_equal():
    assert ic50_log_error(100, "nM", 0.1, "uM") == pytest.approx(0.0)
    assert ic50_log_error(1e-7, "M", 0.1, "uM") == pytest.approx(0.0)
    assert ic50_log_error(100, "uM", 0.1, "uM") == pytest.approx(3.0)


def test_ic50_tolerance_boundary_in_log_units():
    assert score_ic50(ic50(0.19, "uM")).correct  # 0.279 log units off
    assert score_ic50(ic50(0.1 * 10**0.3, "uM")).correct  # exactly on the boundary: inclusive
    assert not score_ic50(ic50(0.2, "uM")).correct  # a factor of 2 is 0.301: just outside
    assert not score_ic50(ic50(0.05, "uM")).correct  # same distance below
    assert score_ic50(ic50(100, "nM")).correct  # same value in another unit
    assert not score_ic50(ic50(100, "uM")).correct


def test_ic50_log_error_is_recorded():
    assert score_ic50(ic50(1.0, "uM")).log_error == pytest.approx(1.0)


def test_wrong_compound_is_wrong_even_with_the_right_number():
    s = score_ic50(ic50(0.1, "uM", compound="B"))
    assert s.format_ok and not s.correct


def test_abstaining_correctly_and_incorrectly():
    cannot = ic50(None, None, status="cannot_determine")
    right = score_ic50(cannot, GOLD_CANNOT)
    assert right.correct and right.abstained and right.gold_answerable is False
    over = score_ic50(cannot, GOLD_IC50)  # gold was readable, model gave up
    assert not over.correct and over.abstained and over.gold_answerable is True
    under = score_ic50(ic50(0.1, "uM"), GOLD_CANNOT)  # gold was not readable, model guessed
    assert not under.correct and under.abstained is False and under.gold_answerable is False
    assert under.log_error is None


def test_abstaining_on_the_wrong_compound_is_still_wrong():
    s = score_ic50(ic50(None, None, compound="B", status="cannot_determine"), GOLD_CANNOT)
    assert not s.correct


def test_max_inhibition_tolerance_is_five_points_inclusive():
    gold = {"status": "ok", "compound": "A", "max_inhibition": 80.0}

    def run(value, compound="A"):
        out = json.dumps({"status": "ok", "compound": compound, "max_inhibition": value})
        return score_answer(out, "max_inhibition", gold, "A", False).correct

    assert run(85.0) and run(75.0) and run(80)
    assert not run(85.1) and not run(74.9)
    assert not run(80.0, compound="B")


def test_complete_needs_the_right_flag_and_compound():
    gold = {"status": "ok", "compound": "A", "complete": True}

    def run(flag, compound="A"):
        out = json.dumps({"status": "ok", "compound": compound, "complete": flag})
        return score_answer(out, "complete", gold, "A", False).correct

    assert run(True) and not run(False) and not run(True, compound="B")


def test_most_potent_is_exact():
    gold = {"status": "ok", "most_potent": "A"}
    good = score_answer('{"status":"ok","most_potent":"A"}', "most_potent", gold, None, False)
    bad = score_answer('{"status":"ok","most_potent":"B"}', "most_potent", gold, None, False)
    assert good.correct and not bad.correct


def test_format_failures_are_never_correct_and_keep_gold_answerability():
    s = score_ic50("The IC50 is about 0.1 uM", GOLD_CANNOT)
    assert not s.format_ok and not s.correct and s.abstained is None and s.gold_answerable is False
    assert not score_answer("{}", "complete", {}, "A", False).format_ok


def test_strict_versus_lenient_on_wrapped_json():
    wrapped = "Sure! " + ic50(0.1, "uM")
    assert not score_ic50(wrapped, lenient=False).format_ok
    assert score_ic50(wrapped, lenient=True).correct


def test_unknown_question_type_is_an_error():
    with pytest.raises(KeyError):
        score_answer("{}", "nonsense", {}, None, False)


# ---------------------------------------------------------------- the key invariant


def test_a_perfect_predictor_scores_100_percent_on_the_real_datasets():
    """Copying the gold back must be correct everywhere, or the metric punishes perfect answers."""
    b = Path("data/datasets/dose_response/test.jsonl")
    a = Path("data/datasets/ocsr/test.jsonl")
    if not (a.exists() and b.exists()):
        pytest.skip("datasets not generated")
    for line in b.read_text().splitlines():
        r = json.loads(line)
        m = r["metadata"]
        s = score_answer(r["answer"], m["question_type"], m["truth"], m["compound"], lenient=False)
        assert s.format_ok and s.correct, r["id"]
    for line in a.read_text().splitlines()[:300]:
        r = json.loads(line)
        s = score_smiles(r["answer"], r["answer"], lenient=False)
        assert s.exact and s.valid and s.tanimoto == pytest.approx(1.0), r["id"]
