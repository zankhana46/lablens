import pytest

from dose_response_truth import UNIT_FACTOR
from guardrails import (
    IC50_SANITY_MOLAR,
    MAX_INHIBITION_SANITY,
    compare_flags,
    dose_response_flags,
    figure_flags,
    smiles_flags,
)
from guardrails import UNIT_FACTOR as OUR_UNIT_FACTOR


def read(smiles="CCO", valid=True, truncated=False):
    return {"smiles": smiles, "valid": valid, "truncated": truncated}


def block(answer=None, valid=True, truncated=False, matches=None):
    out = {"valid": valid, "answer": answer, "truncated": truncated}
    if matches is not None:
        out["answers_the_asked_compound"] = matches
    return out


def ic50(value, unit="M", status="ok"):
    return {"status": status, "compound": "A", "ic50": value, "unit": unit}


def blocks(ic50_answer=None, inhibition=None, **overrides):
    out = {
        "ic50": block(ic50_answer if ic50_answer is not None else ic50(1e-7), matches=True),
        "max_inhibition": block({"max_inhibition": 95.0 if inhibition is None else inhibition}, matches=True),
        "complete": block({"complete": True}, matches=True),
        "most_potent": block({"most_potent": "B"}),
    }
    out.update(overrides)
    return out


def test_unit_table_matches_the_data_modules():
    assert OUR_UNIT_FACTOR == UNIT_FACTOR


def test_smiles_flags():
    assert smiles_flags(read()) == []
    assert smiles_flags(read(valid=False)) == ["invalid_smiles"]
    assert smiles_flags(read(smiles=None, valid=False)) == ["not_a_single_smiles_string"]
    assert smiles_flags(read(truncated=True)) == ["truncated_answer"]
    assert smiles_flags(read(valid=False, truncated=True)) == ["invalid_smiles", "truncated_answer"]


def test_a_clean_dose_response_result_has_no_flags():
    assert dose_response_flags(blocks()) == []


def test_format_problems_are_flagged_per_question():
    flags = dose_response_flags(
        blocks(
            ic50_answer=ic50(1e-7),
            complete=block(None, valid=False),
            most_potent=block({"most_potent": "B"}, truncated=True),
            max_inhibition=block({"max_inhibition": 90}, matches=False),
        )
    )
    assert flags == ["max_inhibition:wrong_compound", "complete:invalid_json", "most_potent:truncated_answer"]


@pytest.mark.parametrize(
    "value, unit, flagged",
    [
        (1e-7, "M", False),  # an ordinary IC50
        (1.43e-11, "M", False),  # the smallest in the ground truth
        (6.31e-4, "M", False),  # the largest in the ground truth
        (1.22e-3, "M", False),  # the model's largest test answer
        (5.68e-12, "M", False),  # the model's smallest test answer
        (1e-14, "M", True),
        (50.0, "M", True),  # 50 molar
        (5e5, "uM", True),  # 0.5 M written in micromolar
        (1e-5, "nM", True),  # 1e-14 M
    ],
)
def test_ic50_sanity_range(value, unit, flagged):
    flags = dose_response_flags(blocks(ic50_answer=ic50(value, unit)))
    assert ("ic50:implausible_magnitude" in flags) is flagged
    assert IC50_SANITY_MOLAR == (1e-13, 1e-2)


def test_cannot_determine_is_never_an_implausible_ic50():
    answer = {"status": "cannot_determine", "compound": "A", "ic50": None, "unit": None}
    assert dose_response_flags(blocks(ic50_answer=answer)) == []


@pytest.mark.parametrize(
    "value, flagged",
    [
        (95.0, False),
        (100.0, False),
        (105.0, False),
        (-4.3, False),
        (108.2, False),
        (-2.1, False),
        (130.0, True),
        (-40.0, True),
    ],
)
def test_max_inhibition_sanity_range_allows_measurement_noise(value, flagged):
    flags = dose_response_flags(blocks(inhibition=value))
    assert ("max_inhibition:implausible_value" in flags) is flagged
    assert MAX_INHIBITION_SANITY == (-25.0, 125.0)


def test_invalid_answers_are_not_range_checked():
    flags = dose_response_flags(blocks(ic50=block(None, valid=False), max_inhibition=block(None, valid=False)))
    assert flags == ["ic50:invalid_json", "max_inhibition:invalid_json"]


def test_figure_flags():
    assert figure_flags("Compound B is more potent.", False) == []
    assert figure_flags("  ", False) == ["empty_answer"]
    assert figure_flags("Compound B is", True) == ["truncated_answer"]


def test_compare_flags_name_the_side():
    assert compare_flags(read(), read()) == []
    assert compare_flags(read(), read(valid=False)) == ["b:invalid_smiles"]
    assert compare_flags(read(truncated=True), read(smiles=None, valid=False)) == [
        "a:truncated_answer",
        "b:not_a_single_smiles_string",
    ]
