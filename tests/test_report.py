import json

import pytest

from report import SMALL_N, build_report, slice_keys

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
ETHANOL = "CCO"


def rec_a(i, smiles, **meta):
    return {"id": f"a{i}", "task": "image_to_smiles", "answer": smiles, "metadata": meta}


STYLE = {"black_white": True, "rotate": 30.0, "jpeg_quality": None}


def rec_b(i, qtype, truth, compound, hard=False, n=2, unit="uM", bars="sd"):
    meta = {
        "question_type": qtype,
        "truth": truth,
        "compound": compound,
        "hard": hard,
        "n_compounds": n,
        "spec": {"unit": unit, "error_bars": bars},
    }
    return {"id": f"b{i}", "task": "dose_response_qa", "answer": json.dumps(truth), "metadata": meta}


IC50_OK = {"status": "ok", "compound": "A", "ic50": 0.1, "unit": "uM"}
IC50_NO = {"status": "cannot_determine", "compound": "A", "ic50": None, "unit": None}
MAXI = {"status": "ok", "compound": "A", "max_inhibition": 80.0}
COMPLETE = {"status": "ok", "compound": "A", "complete": True}
POTENT = {"status": "ok", "most_potent": "A"}


def dataset_b():
    return [
        rec_b(0, "ic50", IC50_OK, "A"),
        rec_b(1, "ic50", IC50_NO, "A", hard=True),
        rec_b(2, "max_inhibition", MAXI, "A"),
        rec_b(3, "complete", COMPLETE, "A", unit="nM"),
        rec_b(4, "most_potent", POTENT, None),
    ]


def gold_outputs(records):
    return [r["answer"] for r in records]


# ---------------------------------------------------------------- Task B


def test_perfect_predictions_score_one_in_both_modes():
    recs = dataset_b()
    rep = build_report(recs, gold_outputs(recs))
    for mode in ("strict", "lenient"):
        o = rep[mode]["overall"]
        assert o["correct"]["estimate"] == 1.0 and o["format_ok"]["estimate"] == 1.0
        assert o["correct_macro_by_type"] == 1.0


def test_wrapped_json_costs_strict_but_not_lenient():
    recs = dataset_b()
    outs = gold_outputs(recs)
    outs[2] = "Sure! " + outs[2]
    rep = build_report(recs, outs)
    assert rep["strict"]["overall"]["correct"]["estimate"] == 0.8
    assert rep["lenient"]["overall"]["correct"]["estimate"] == 1.0
    assert rep["strict"]["by_type"]["max_inhibition"]["format_ok"]["estimate"] == 0.0


def test_format_failures_stay_in_the_denominator():
    recs = dataset_b()
    rep = build_report(recs, ["garbage"] * len(recs))
    o = rep["strict"]["overall"]
    assert o["n"] == 5 and o["correct"]["estimate"] == 0.0 and o["format_ok"]["estimate"] == 0.0


def test_over_and_under_abstention_are_measured_on_the_right_items():
    recs = dataset_b()
    outs = gold_outputs(recs)
    outs[0] = json.dumps({"status": "cannot_determine", "compound": "A", "ic50": None, "unit": None})  # gave up
    outs[1] = json.dumps(IC50_OK)  # guessed on an unreadable plot
    a = build_report(recs, outs)["strict"]["ic50_abstention"]
    assert (a["n_readable"], a["n_unreadable"]) == (1, 1)
    assert a["over_abstention"]["estimate"] == 1.0 and a["under_abstention"]["estimate"] == 1.0


def test_log_error_is_summarised_for_answered_ic50_questions():
    recs = dataset_b()[:1]
    out = [json.dumps({**IC50_OK, "ic50": 1.0})]  # one log unit too high
    a = build_report(recs, out)["strict"]["ic50_abstention"]
    assert a["log_error_median"] == 1.0 and a["log_error_mean"]["estimate"] == 1.0


def test_task_b_slices_and_small_n_flag():
    recs = dataset_b()
    s = build_report(recs, gold_outputs(recs))["strict"]["slices"]
    assert s["hard"]["True"]["n"] == 1 and s["hard"]["False"]["n"] == 4
    assert s["unit"]["nM"]["n"] == 1
    assert all(block["small_n"] for block in s["hard"].values()) and SMALL_N > 5


def test_report_has_no_nan_so_it_is_valid_json():
    recs = [rec_b(0, "complete", COMPLETE, "A")]  # no ic50 items: abstention blocks are empty
    rep = build_report(recs, gold_outputs(recs))
    json.loads(json.dumps(rep), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert rep["strict"]["ic50_abstention"]["log_error_median"] is None


# ---------------------------------------------------------------- Task A


def dataset_a():
    return [
        rec_a(0, ASPIRIN, style=STYLE),
        rec_a(1, ETHANOL, style={**STYLE, "black_white": False, "jpeg_quality": 50}),
        rec_a(2, "C" * 45, dataset="real", subset="USPTO", in_scope=False, heavy_atoms=45),
    ]


def test_task_a_perfect_and_partial_credit():
    recs = dataset_a()
    perfect = build_report(recs, gold_outputs(recs))["strict"]["overall"]
    assert perfect["exact"]["estimate"] == 1.0 and perfect["tanimoto"]["estimate"] == 1.0
    outs = gold_outputs(recs)
    outs[1] = "CCCO"  # valid but wrong
    mixed = build_report(recs, outs)["strict"]["overall"]
    assert mixed["valid"]["estimate"] == 1.0
    assert mixed["exact"]["estimate"] == pytest.approx(2 / 3, abs=1e-5)
    assert 0.0 < mixed["tanimoto"]["estimate"] < 1.0


def test_task_a_chatty_output_strict_vs_lenient():
    recs = dataset_a()[:1]
    rep = build_report(recs, [f"The SMILES is {ASPIRIN}."])
    assert rep["strict"]["overall"]["exact"]["estimate"] == 0.0
    assert rep["lenient"]["overall"]["exact"]["estimate"] == 1.0


def test_task_a_slices_use_heavy_atoms_style_and_real_subset():
    recs = dataset_a()
    s = build_report(recs, gold_outputs(recs))["strict"]["slices"]
    assert s["heavy_atoms"][">40"]["n"] == 1  # stored heavy_atoms is used for the real item
    assert s["heavy_atoms"]["<=15"]["n"] == 2 and s["black_white"]["True"]["n"] == 1 and s["jpeg"]["True"]["n"] == 1
    assert s["subset"]["USPTO"]["n"] == 1 and s["in_scope"]["False"]["n"] == 1
    assert "subset" not in slice_keys(recs[0])


def test_mixed_tasks_are_rejected():
    with pytest.raises(ValueError):
        build_report([dataset_a()[0], dataset_b()[0]], ["x", "y"])
