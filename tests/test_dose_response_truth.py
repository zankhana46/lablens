from dataclasses import replace

import pytest

from dose_response_spec import sample_spec
from dose_response_truth import (
    answer_complete,
    answer_ic50,
    answer_max_inhibition,
    answer_most_potent,
    fourpl,
    ic50_visible,
    is_complete,
    max_inhibition,
    most_potent,
    sig_figs,
)

BASE = sample_spec(42, "p0")
CONC = tuple(10.0**e for e in range(-9, -2))  # 1 nM .. 1 mM, 7 points (shape is all that matters)


def build(*compounds, unit="uM"):
    return replace(BASE, compounds=tuple(compounds), conc_molar=CONC, unit=unit)


def cpd(ic50, hill=1.0, bottom=0.0, top=100.0, name="A"):
    return replace(BASE.compounds[0], name=name, ic50_molar=ic50, hill=hill, bottom=bottom, top=top)


def test_curve_is_halfway_at_ic50_and_hits_plateaus():
    c = cpd(1e-6, bottom=10, top=90)
    assert fourpl(1e-6, c) == pytest.approx(50.0)
    assert fourpl(1e-15, c) == pytest.approx(10.0, abs=1e-3)
    assert fourpl(1.0, c) == pytest.approx(90.0, abs=1e-3)


def test_ic50_is_reported_in_axis_units_with_three_significant_figures():
    c = cpd(3.14159e-7)
    assert answer_ic50(build(c, unit="nM"), c) == {"status": "ok", "compound": "A", "ic50": 314.0, "unit": "nM"}
    assert answer_ic50(build(c, unit="uM"), c)["ic50"] == 0.314
    assert answer_ic50(build(c, unit="M"), c)["ic50"] == 3.14e-7  # tiny values must not round to 0


def test_ic50_outside_plotted_range_is_cannot_determine():
    for ic50 in (1e-11, 1e-1):
        c = cpd(ic50)
        assert not ic50_visible(build(c), c)
        assert answer_ic50(build(c), c) == {"status": "cannot_determine", "compound": "A", "ic50": None, "unit": None}


def test_complete_needs_both_plateaus():
    mid = cpd(1e-6)  # centre of a 6-decade range, hill 1: both ends are far past 90/10%
    assert is_complete(build(mid), mid)
    weak = cpd(1e-3)  # only 50% of the range at the highest dose: never reaches the top
    assert not is_complete(build(weak), weak)
    potent = cpd(1e-10)  # already 91% of the range at the lowest concentration
    assert not is_complete(build(potent), potent)


def test_complete_threshold_is_ten_percent():
    # hill 1, lowest conc 1e-9: fraction = 1/(1 + IC50/1e-9); it equals 0.1 exactly at IC50 = 9e-9
    just_ok, just_not = cpd(9.1e-9), cpd(8.9e-9)
    assert is_complete(build(just_ok), just_ok)  # fraction 0.099
    assert not is_complete(build(just_not), just_not)  # fraction 0.101


def test_max_inhibition_is_the_noise_free_value_at_the_highest_concentration():
    c = cpd(1e-4, bottom=0, top=100)  # at 1e-3 M with hill 1: 100 / (1 + 0.1) = 90.909...
    assert max_inhibition(build(c), c) == 90.9
    assert answer_max_inhibition(build(c), c) == {"status": "ok", "compound": "A", "max_inhibition": 90.9}


def test_complete_answer_shape():
    c = cpd(1e-6)
    assert answer_complete(build(c), c) == {"status": "ok", "compound": "A", "complete": True}


def test_most_potent_is_lowest_ic50_when_clearly_separated():
    a, b = cpd(1e-6, name="A"), cpd(1e-5, name="B")  # 1 log apart
    assert most_potent(build(a, b)).name == "A"
    assert answer_most_potent(build(b, a)) == {"status": "ok", "most_potent": "A"}


def test_most_potent_is_not_askable_when_ambiguous_or_single():
    a, b = cpd(1e-6, name="A"), cpd(1.5e-6, name="B")  # 0.18 log units apart
    assert most_potent(build(a, b)) is None and answer_most_potent(build(a, b)) is None
    assert most_potent(build(a)) is None


def test_sig_figs():
    assert sig_figs(0.000123456) == 0.000123
    assert sig_figs(98765.4) == 98800.0


def test_every_sampled_spec_yields_well_formed_answers():
    for i in range(300):
        s = sample_spec(7, f"p{i}")
        for c in s.compounds:
            a = answer_ic50(s, c)
            assert a["status"] in ("ok", "cannot_determine")
            assert (a["ic50"] is None) == (a["status"] == "cannot_determine")
            if a["ic50"] is not None:
                assert a["ic50"] > 0
            assert -10 < max_inhibition(s, c) < 120


def test_incomplete_curves_come_only_from_the_deliberate_share():
    # Regression guard: shallow hills used to make ~45% of curves incomplete by accident.
    specs = [sample_spec(11, f"p{i}") for i in range(1500)]
    compounds = [(s, c) for s in specs for c in s.compounds]
    incomplete = sum(not is_complete(s, c) for s, c in compounds) / len(compounds)
    assert 0.20 < incomplete < 0.36
    in_range = [(s, c) for s, c in compounds if ic50_visible(s, c)]
    assert 0.05 < 1 - len(in_range) / len(compounds) < 0.13  # ~8% unanswerable IC50s


def test_missing_plateaus_names_the_end_without_a_plateau():
    from dose_response_truth import missing_plateaus

    spec = sample_spec(42, "test_00000")
    c = spec.compounds[0]
    assert missing_plateaus(spec, replace(c, ic50_molar=spec.conc_molar[-1] * 30, hill=1.0)) == "high"
    assert missing_plateaus(spec, replace(c, ic50_molar=spec.conc_molar[0] / 30, hill=1.0)) == "low"
    assert (
        missing_plateaus(spec, replace(c, ic50_molar=spec.conc_molar[0] ** 0.5 * spec.conc_molar[-1] ** 0.5, hill=0.3))
        == "both"
    )


def test_borderline_flags_curves_close_to_the_ten_percent_threshold():
    from dose_response_truth import COMPLETE_TOL, is_borderline_complete, plateau_fractions

    spec = sample_spec(42, "test_00000")
    c = spec.compounds[0]
    # place the IC50 so the curve is exactly at the threshold at the highest concentration:
    # fraction f = 1/(1+(ic50/conc)^h)  =>  ic50 = conc * (1/f - 1)^(1/h)
    f = 1 - COMPLETE_TOL
    edge = replace(c, hill=1.0, ic50_molar=spec.conc_molar[-1] * (1 / f - 1))
    assert plateau_fractions(spec, edge)[1] == pytest.approx(f)
    assert is_borderline_complete(spec, edge)
    clear = replace(c, hill=1.0, ic50_molar=spec.conc_molar[-1] / 1e4)
    assert not is_borderline_complete(spec, clear)


def test_complete_and_missing_plateaus_agree_everywhere_in_the_test_set():
    from dose_response_truth import is_complete, missing_plateaus

    for i in range(100):
        spec = sample_spec(42, f"test_{i:05d}")
        for c in spec.compounds:
            assert (missing_plateaus(spec, c) is None) == is_complete(spec, c)
