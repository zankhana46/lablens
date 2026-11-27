import json
import math

import pytest

from build_free_text import BUILDERS, CONC_FACTOR, RATIO_FACTOR, TOP_TOLERANCE, build_type, fmt, source_plots
from dose_response_spec import sample_spec
from dose_response_truth import UNIT_FACTOR, is_complete, missing_plateaus

DATA = __import__("pathlib").Path("data")
IDS = [f"test_{i:05d}" for i in range(600)]
PATHS = {p: f"images/{p}.jpg" for p in IDS}


@pytest.fixture(scope="module")
def built():
    return {q: build_type(q, IDS, PATHS, 42, 12) for q in BUILDERS}


def test_every_type_yields_the_requested_number_with_unique_ids(built):
    for q, records in built.items():
        assert len(records) == 12
        assert len({r["id"] for r in records}) == 12
        assert all(r["metadata"]["question_type"] == q for r in records)


def test_building_is_deterministic(built):
    again = build_type("ranking", IDS, PATHS, 42, 12)
    assert again == built["ranking"]


def test_every_record_has_a_question_and_at_least_one_fact(built):
    for records in built.values():
        for r in records:
            assert r["question"].endswith("Answer in 2-4 sentences.")
            assert r["metadata"]["facts"] and all(f["statement"] and f["truth"] for f in r["metadata"]["facts"])


def test_potency_pair_is_clearly_separated_and_ratio_range_is_around_the_truth(built):
    for r in built["potency_ratio"]:
        spec = sample_spec(42, r["metadata"]["plot_id"])
        winner, other = (next(c for c in spec.compounds if c.name == n) for n in r["metadata"]["compounds"])
        assert winner.ic50_molar < other.ic50_molar
        ratio = other.ic50_molar / winner.ic50_molar
        assert ratio >= 10**0.5 - 1e-9  # at least 0.5 log10 apart
        low, high = ratio / RATIO_FACTOR, ratio * RATIO_FACTOR
        assert low > 1  # the accepted range never includes 'equally potent'
        assert r["metadata"]["facts"][1]["accepted"] == f"{fmt(low)}x to {fmt(high)}x"
        assert r["metadata"]["facts"][0]["truth"] == winner.name


def test_ranking_order_matches_ic50_order(built):
    for r in built["ranking"]:
        spec = sample_spec(42, r["metadata"]["plot_id"])
        expected = " > ".join(c.name for c in sorted(spec.compounds, key=lambda c: c.ic50_molar))
        assert r["metadata"]["facts"][0]["truth"] == expected and len(spec.compounds) == 3


def test_curve_shape_only_asks_clear_cases(built):
    for r in built["curve_shape"]:
        spec = sample_spec(42, r["metadata"]["plot_id"])
        c = next(c for c in spec.compounds if c.name == r["metadata"]["compounds"][0])
        assert is_complete(spec, c)
        assert c.hill >= 1.5 or c.hill <= 0.9
        top, steep = r["metadata"]["facts"]
        assert top["accepted"] == f"{c.top - TOP_TOLERANCE:.1f}% to {c.top + TOP_TOLERANCE:.1f}%"
        assert steep["truth"] == ("steep" if c.hill >= 1.5 else "gradual")


def test_completeness_alternates_and_missing_end_matches_truth(built):
    for i, r in enumerate(built["completeness"]):
        spec = sample_spec(42, r["metadata"]["plot_id"])
        c = next(c for c in spec.compounds if c.name == r["metadata"]["compounds"][0])
        facts = r["metadata"]["facts"]
        assert is_complete(spec, c) == (i % 2 == 0)
        if is_complete(spec, c):
            assert len(facts) == 1
        else:
            assert len(facts) == 2
            assert missing_plateaus(spec, c) in {"low", "high", "both"}
            assert {"low": "bottom", "high": "top", "both": "both"}[missing_plateaus(spec, c)] in facts[1]["truth"]


def test_summary_uses_axis_units_and_true_series_ends(built):
    for r in built["summary"]:
        spec = sample_spec(42, r["metadata"]["plot_id"])
        count, rng, unit = r["metadata"]["facts"]
        assert count["truth"] == str(len(spec.compounds)) and unit["truth"] == spec.unit
        low = spec.conc_molar[0] / UNIT_FACTOR[spec.unit]
        assert rng["truth"].startswith(f"{fmt(low)} to ")
        assert math.isclose(CONC_FACTOR, 2.0)


def test_the_committed_dataset_matches_its_manifest_and_the_images_exist():
    path = DATA / "datasets/free_text/test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    manifest = json.loads((DATA / "datasets/free_text/manifest.json").read_text())
    assert len(rows) == manifest["items"] == 200
    assert sum(len(r["metadata"]["facts"]) for r in rows) == manifest["facts"]
    ids, image_paths = source_plots(DATA)
    assert all(
        r["metadata"]["plot_id"] in ids and r["image_path"] == image_paths[r["metadata"]["plot_id"]] for r in rows
    )


def test_fmt_uses_plain_digits_and_three_significant_figures():
    assert fmt(13612.3) == "13600" and fmt(0.42871) == "0.429" and fmt(9.14159) == "9.14"
