import json

import pytest

from parsing import extract_json_object, parse_answer, parse_smiles

IC50 = {"status": "ok", "compound": "Cpd-1", "ic50": 0.31, "unit": "uM"}


def j(**changes):
    return json.dumps({**IC50, **changes})


# ---- SMILES ----


def test_strict_smiles_accepts_only_the_bare_string():
    assert parse_smiles("  CC(=O)O\n", lenient=False) == "CC(=O)O"
    assert parse_smiles("The SMILES is CCO", lenient=False) is None
    assert parse_smiles("```CCO```", lenient=False) is None
    assert parse_smiles("", lenient=False) is None


def test_strict_returns_invalid_chemistry_unjudged():
    assert parse_smiles("C1CC", lenient=False) == "C1CC"  # validity is a separate metric


def test_lenient_smiles_unwraps_prose_and_fences():
    assert parse_smiles("The SMILES is CCO.", lenient=True) == "CCO"
    assert parse_smiles("```\nCC(=O)Oc1ccccc1C(=O)O\n```", lenient=True) == "CC(=O)Oc1ccccc1C(=O)O"
    assert parse_smiles('Answer: "c1ccccc1"', lenient=True) == "c1ccccc1"


def test_lenient_picks_the_longest_parsing_token_and_gives_up_on_garbage():
    assert parse_smiles("maybe CCO or CCCCO", lenient=True) == "CCCCO"
    assert parse_smiles("I cannot read this image", lenient=True) is None


def test_lenient_keeps_brackets_and_stereo():
    assert parse_smiles("[C@H](N)(C)C(=O)O", lenient=True) == "[C@H](N)(C)C(=O)O"


# ---- JSON extraction ----


def test_extract_json_object_handles_prose_fences_and_braces_in_strings():
    assert extract_json_object('Sure! {"a": 1} hope that helps') == '{"a": 1}'
    assert extract_json_object('```json\n{"a": {"b": 2}}\n```') == '{"a": {"b": 2}}'
    assert extract_json_object('{"name": "x}y"}') == '{"name": "x}y"}'
    assert extract_json_object("no braces") is None
    assert extract_json_object('{"unclosed": 1') is None


# ---- Task B answers ----


def test_valid_answer_parses_in_both_modes():
    for lenient in (False, True):
        r = parse_answer(j(), "ic50", lenient)
        assert r.error is None and r.answer.ic50 == 0.31


def test_integers_are_fine_for_numbers_but_strings_are_not():
    assert parse_answer(j(ic50=5), "ic50", False).error is None
    assert parse_answer(j(ic50="0.31"), "ic50", False).error is not None
    assert parse_answer(json.dumps({"status": "ok", "compound": "A", "complete": "true"}), "complete", False).error


def test_extra_missing_and_wrong_keys_are_rejected():
    assert parse_answer(j(extra=1), "ic50", False).error is not None
    assert parse_answer(json.dumps({"status": "ok", "compound": "A"}), "max_inhibition", False).error is not None
    assert parse_answer(j(unit="mM"), "ic50", False).error is not None


def test_ic50_status_and_values_must_agree():
    assert parse_answer(j(status="cannot_determine"), "ic50", False).error is not None  # still has a value
    ok = parse_answer(j(status="cannot_determine", ic50=None, unit=None), "ic50", False)
    assert ok.error is None and ok.answer.ic50 is None
    assert parse_answer(j(ic50=None), "ic50", False).error is not None  # ok but no value
    assert parse_answer(j(ic50=-1), "ic50", False).error is not None


def test_cannot_determine_is_only_allowed_for_ic50():
    bad = json.dumps({"status": "cannot_determine", "compound": "A", "max_inhibition": 50})
    assert parse_answer(bad, "max_inhibition", False).error is not None


def test_nan_and_infinity_are_rejected():
    for token in ("NaN", "Infinity"):
        raw = f'{{"status":"ok","compound":"A","max_inhibition":{token}}}'
        assert parse_answer(raw, "max_inhibition", False).error is not None


def test_strict_rejects_wrapping_that_lenient_forgives():
    wrapped = "Here is the answer:\n```json\n" + j() + "\n```"
    assert parse_answer(wrapped, "ic50", lenient=False).error is not None
    assert parse_answer(wrapped, "ic50", lenient=True).error is None


def test_lenient_does_not_repair_wrong_content():
    wrapped = "Sure: " + j(ic50="0.31")
    assert parse_answer(wrapped, "ic50", lenient=True).error is not None


def test_no_json_at_all():
    r = parse_answer("I cannot tell.", "ic50", lenient=True)
    assert r.answer is None and r.error == "no JSON object found"


@pytest.mark.parametrize("qtype", ["ic50", "max_inhibition", "complete", "most_potent"])
def test_every_dataset_answer_parses_strictly(qtype):
    # The training targets themselves must satisfy the schema, or the metric would punish perfect answers.
    from pathlib import Path

    path = Path("data/datasets/dose_response/test.jsonl")
    if not path.exists():
        pytest.skip("dataset not generated")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if r["metadata"]["question_type"] == qtype]
    assert rows
    assert all(parse_answer(r["answer"], qtype, lenient=False).error is None for r in rows)
