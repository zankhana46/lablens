import math
from itertools import pairwise

from dose_response_spec import DECADES, MIN_SEPARATION, POINTS, UNITS, sample_spec

SPECS = [sample_spec(42, f"p{i}") for i in range(600)]


def test_same_seed_and_id_give_identical_spec():
    assert sample_spec(42, "p7") == sample_spec(42, "p7")
    assert sample_spec(42, "p7") != sample_spec(42, "p8")
    assert sample_spec(42, "p7") != sample_spec(43, "p7")


def test_concentration_series_is_valid():
    for s in SPECS:
        c = s.conc_molar
        assert len(c) in POINTS
        assert list(c) == sorted(c)
        decades = math.log10(c[-1] / c[0])
        assert DECADES[0] - 1e-9 <= decades <= DECADES[1] + 1e-9
        assert 10**-5.5 / 1.01 <= c[-1] <= 10**-3.0 * 1.01  # realistic molar values
        assert s.unit in UNITS


def test_compound_parameters_and_names_are_valid():
    for s in SPECS:
        names = [c.name for c in s.compounds]
        assert len(set(names)) == len(names) and 1 <= len(names) <= 3
        assert len({c.marker for c in s.compounds}) == len(names)
        for c in s.compounds:
            assert c.top - c.bottom >= 50
            assert 0.6 <= c.hill <= 2.5


def test_single_compound_plot_always_shows_its_name():
    for s in SPECS:
        assert s.name_display in ("legend", "title")
        if len(s.compounds) > 1:
            assert s.name_display == "legend"


def test_normal_plots_keep_ic50s_well_separated_hard_plots_do_not():
    saw_close_hard = False
    for s in SPECS:
        logs = sorted(math.log10(c.ic50_molar) for c in s.compounds)
        gaps = [b - a for a, b in pairwise(logs)]
        if not s.hard:
            assert all(g >= MIN_SEPARATION - 1e-9 for g in gaps)
        elif gaps and min(gaps) < 0.25:
            saw_close_hard = True
    assert saw_close_hard


def test_mix_roughly_matches_design():
    n = len(SPECS)
    assert 0.08 < sum(s.hard for s in SPECS) / n < 0.25
    one = sum(len(s.compounds) == 1 for s in SPECS) / n
    assert 0.3 < one < 0.5
    assert {s.unit for s in SPECS} == set(UNITS)
