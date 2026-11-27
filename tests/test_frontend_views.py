"""The page text is built from REAL tool results (tools.* run against a scripted model),
so these tests cannot drift from the shapes the tools actually return."""

import json

import pytest

import tools
import views
from client import Reply
from generate_dose_response import TEMPLATES


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"png")
    return str(path)


def ask_with(text):
    return lambda model, path, question: Reply(text, "stop", 0.1)


def dose_result(image, **overrides):
    good = {
        "ic50": '{"status":"ok","compound":"Compound A","ic50":1.2e-07,"unit":"M"}',
        "max_inhibition": '{"status":"ok","compound":"Compound A","max_inhibition":96.5}',
        "complete": '{"status":"ok","compound":"Compound A","complete":true}',
        "most_potent": '{"status":"ok","most_potent":"Compound B"}',
    }
    good.update(overrides)
    answers = {TEMPLATES[k].format(name="Compound A"): v for k, v in good.items()}
    return tools.analyze_dose_response(lambda m, p, q: Reply(answers[q], "stop", 0), image, "Compound A")


# ---------------------------------------------------------------- flags


def test_flags_are_explained_in_plain_words():
    assert views.explain_flag("invalid_smiles") == "the answer is not a valid SMILES string"
    assert views.explain_flag("ic50:invalid_json").startswith("IC50: the answer was not valid JSON")
    assert views.explain_flag("b:invalid_smiles") == "second image: the answer is not a valid SMILES string"
    assert views.explain_flag("max_inhibition:implausible_value").startswith("Maximum inhibition: ")
    assert views.explain_flag("brand_new_flag") == "brand new flag"  # an unknown flag is still shown, never dropped


def test_no_flags_does_not_claim_the_answer_is_right():
    text = views.flags_markdown([])
    assert "No automatic warnings" in text and "does not mean the answer is right" in text
    assert views.flags_markdown(["invalid_smiles"]).startswith("**Warnings**")


# ---------------------------------------------------------------- molecules


def test_a_valid_answer_is_shown_with_a_picture(image):
    view = views.smiles_view(tools.image_to_smiles(ask_with("OCC"), image))
    assert view["smiles"] == "OCC" and view["canonical"] == "CCO" and view["formula"] == "C2H6O"
    assert view["status"].startswith("Valid SMILES") and "not mean it is the right molecule" in view["status"]
    assert view["picture"] is not None and view["picture"].size == views.STRUCTURE_SIZE
    assert "No automatic warnings" in view["flags"] and view["caveat"]


def test_an_invalid_answer_is_shown_as_invalid_without_a_picture(image):
    view = views.smiles_view(tools.image_to_smiles(ask_with("C1CC(("), image))
    assert view["status"].startswith("**Not valid.**") and view["picture"] is None
    assert view["smiles"] == "C1CC((" and view["canonical"] == ""
    assert "not a valid SMILES string" in view["flags"]


def test_prose_is_shown_as_the_raw_answer(image):
    view = views.smiles_view(tools.image_to_smiles(ask_with("The molecule is ethanol."), image))
    assert view["smiles"] == "The molecule is ethanol." and view["picture"] is None
    assert "not a single SMILES string" in view["status"]


def test_draw_smiles_handles_nothing_and_garbage():
    assert views.draw_smiles(None) is None and views.draw_smiles("") is None and views.draw_smiles("C1CC((") is None
    assert views.draw_smiles("c1ccccc1") is not None


# ---------------------------------------------------------------- dose-response


def test_the_four_answers_are_shown_in_words(image):
    rows = views.dose_rows(dose_result(image))
    assert [r[0] for r in rows] == list(views.QUESTION_LABELS.values())
    assert [r[1] for r in rows] == ["1.2e-07 M", "96.5 %", "complete", "Compound B"]
    assert all(r[2] == "ok" and r[3] == "" for r in rows)


def test_cannot_determine_and_not_complete_are_worded(image):
    result = dose_result(
        image,
        ic50='{"status":"cannot_determine","compound":"Compound A","ic50":null,"unit":null}',
        complete='{"status":"ok","compound":"Compound A","complete":false}',
    )
    rows = views.dose_rows(result)
    assert rows[0][1] == "cannot be determined from the plot" and rows[2][1] == "not complete"


def test_a_bad_answer_is_shown_as_invalid_with_its_raw_text(image):
    rows = views.dose_rows(dose_result(image, ic50="about 100 nM"))
    assert rows[0][1:3] == ["about 100 nM", "invalid"] and "did not parse" in rows[0][3]
    assert rows[1][2] == "ok"  # the other answers are unaffected


def test_a_wrong_compound_is_noted(image):
    other = '{"status":"ok","compound":"Compound C","ic50":1e-07,"unit":"M"}'
    rows = views.dose_rows(dose_result(image, ic50=other))
    assert rows[0][2] == "ok" and "different compound" in rows[0][3]


def test_a_long_unparsed_answer_is_cut_short(image):
    assert len(views.dose_rows(dose_result(image, ic50="x" * 500))[0][1]) == 120


# ---------------------------------------------------------------- comparison


def compare_result(image, image_b, first, second):
    answers = {"x.png": first, "y.png": second}
    return tools.compare_molecules(lambda m, p, q: Reply(answers[p.name], "stop", 0), image, image_b)


def test_same_and_different_molecules_are_worded(tmp_path, image):
    image_b = tmp_path / "y.png"
    image_b.write_bytes(b"png")
    same = views.compare_view(compare_result(image, str(image_b), "OCC", "CCO"))
    assert same["summary"].startswith("**Same molecule**") and "1.00" in same["summary"]
    different = views.compare_view(compare_result(image, str(image_b), "CCO", "c1ccccc1O"))
    assert different["summary"].startswith("**Different molecules**")
    assert same["picture_a"] is not None and different["picture_b"] is not None


def test_no_comparison_when_a_read_is_invalid(tmp_path, image):
    image_b = tmp_path / "y.png"
    image_b.write_bytes(b"png")
    view = views.compare_view(compare_result(image, str(image_b), "CCO", "C1CC(("))
    assert (
        view["summary"].startswith("**No comparison.**") and view["picture_b"] is None and view["picture_a"] is not None
    )
    assert "second image" in view["flags"]


# ---------------------------------------------------------------- About tab and banner


def interval(x):
    return {"estimate": x, "low": x - 0.02, "high": x + 0.02, "n": 100}


INFO = {
    "base_model": {"id": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3"},
    "adapters": {
        "task_a": {"hub_repo": "u/a", "adapter_sha256": "abcdef1234567890"},
        "task_b": {"hub_repo": "u/b", "adapter_sha256": None},
    },
    "server_reachable": True,
    "measured": {
        "task_a": {
            "test_set": "synthetic test set",
            "items": 1000,
            "valid": interval(0.8),
            "exact": interval(0.2),
            "tanimoto": interval(0.5),
        },
        "task_a_real": {
            "test_set": "real patent drawings",
            "items": 945,
            "valid": interval(0.75),
            "exact": interval(0.06),
            "tanimoto": interval(0.34),
        },
        "task_b": {
            "test_set": "synthetic dose-response test set",
            "items": 1200,
            "correct": interval(0.78),
            "correct_by_question_type": {"ic50": interval(0.55)},
        },
    },
    "license": "Qwen RESEARCH LICENSE AGREEMENT: non-commercial research use only",
}


def test_banner_quotes_the_measured_exact_match_rates():
    text = views.banner(INFO)
    assert "Research demo" in text and "20.0% (18.0-22.0)" in text and "6.0% (4.0-8.0)" in text
    assert "real patent drawings" in text


def test_banner_without_measurements_makes_no_numeric_claim():
    text = views.banner({**INFO, "measured": None})
    assert "Research demo" in text and "%" not in text


def test_about_lists_model_adapters_and_numbers():
    text = views.about_markdown(INFO)
    assert "66285546d2b8" in text and "`abcdef123456`" in text and "unknown" in text
    assert "Model server: reachable" in text and "synthetic test set" in text and "ic50 55.0% (53.0-57.0)" in text
    assert "only" in text and "Qwen RESEARCH LICENSE" in text


def test_about_without_measurements_says_so():
    text = views.about_markdown({**INFO, "measured": None, "server_reachable": False})
    assert "not available" in text and "Model server: not reachable" in text
    json.dumps(text)  # plain text, nothing odd in it
