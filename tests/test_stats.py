import math

import numpy as np
import pytest

from stats import bootstrap_interval, paired_difference, proportion, wilson_interval


def test_wilson_matches_known_reference_values():
    # Reference values for 95% Wilson intervals (e.g. from standard tables / statsmodels).
    half = wilson_interval(5, 10)
    assert (half.low, half.high) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    none = wilson_interval(0, 10)
    assert none.low == 0.0 and none.high == pytest.approx(0.2775, abs=1e-4)
    allof = wilson_interval(10, 10)
    assert allof.high == 1.0 and allof.low == pytest.approx(0.7225, abs=1e-4)


def test_wilson_stays_in_bounds_and_contains_the_estimate():
    for n in (1, 2, 7, 39, 1200):
        for k in range(0, n + 1, max(1, n // 7)):
            i = wilson_interval(k, n)
            assert 0.0 <= i.low <= i.estimate <= i.high <= 1.0


def test_wilson_narrows_with_more_data():
    small, large = wilson_interval(20, 40), wilson_interval(500, 1000)
    assert (large.high - large.low) < (small.high - small.low)


def test_wilson_edge_cases():
    assert wilson_interval(0, 0).n == 0 and math.isnan(wilson_interval(0, 0).estimate)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_proportion_from_flags():
    i = proportion([True, True, False, True])
    assert i.estimate == 0.75 and i.n == 4


def test_bootstrap_is_deterministic_and_seed_dependent():
    values = list(np.random.default_rng(0).normal(size=100))
    assert bootstrap_interval(values, seed=1) == bootstrap_interval(values, seed=1)
    assert bootstrap_interval(values, seed=1) != bootstrap_interval(values, seed=2)


def test_bootstrap_constant_data_has_zero_width_and_empty_is_nan():
    i = bootstrap_interval([0.7] * 50)
    assert (i.estimate, i.low, i.high, i.n) == (pytest.approx(0.7), pytest.approx(0.7), pytest.approx(0.7), 50)
    assert bootstrap_interval([]).n == 0


def test_bootstrap_width_matches_theory_for_a_known_distribution():
    values = np.random.default_rng(7).normal(0, 1, 400)
    i = bootstrap_interval(values)
    expected = 2 * 1.96 / math.sqrt(400)  # width of the normal-theory interval for the mean
    assert i.low < i.estimate < i.high
    assert (i.high - i.low) == pytest.approx(expected, rel=0.25)


def test_paired_difference_detects_a_consistent_improvement():
    rng = np.random.default_rng(3)
    a = rng.random(300) < 0.5
    b = a | (rng.random(300) < 0.3)  # b is a, plus extra successes
    d = paired_difference(a.astype(float), b.astype(float))
    assert d.estimate > 0 and d.low > 0 and d.prob_b_better > 0.99


def test_paired_difference_of_identical_models_is_zero():
    x = [1.0, 0.0, 1.0, 1.0, 0.0] * 20
    d = paired_difference(x, x)
    assert d.estimate == 0 and d.low == 0 and d.high == 0 and d.prob_b_better == 0


def test_pairing_is_tighter_than_ignoring_pairing():
    # Two models that agree on most items: the paired interval must be narrower than an unpaired one.
    rng = np.random.default_rng(5)
    difficulty = rng.random(500)
    a = (rng.random(500) > difficulty).astype(float)
    b = np.where(rng.random(500) < 0.9, a, 1 - a)  # b copies a 90% of the time
    paired = paired_difference(a, b)
    ia, ib = bootstrap_interval(a), bootstrap_interval(b)
    unpaired_width = math.sqrt((ia.high - ia.low) ** 2 + (ib.high - ib.low) ** 2)
    assert (paired.high - paired.low) < unpaired_width


def test_paired_requires_equal_lengths():
    with pytest.raises(ValueError):
        paired_difference([1.0], [1.0, 0.0])
