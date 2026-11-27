from dataclasses import replace

import numpy as np
import pytest

from dose_response_render import choose_legend_corner, draw, legend_box, render, replicate_data
from dose_response_spec import sample_spec
from rdkit_render import degrade, save_image

SPEC = sample_spec(42, "p3")


def pixels(img):
    return np.asarray(img)


def test_render_is_deterministic_and_rgb():
    a, b = render(SPEC), render(SPEC)
    assert a.mode == "RGB" and np.array_equal(pixels(a), pixels(b))


def test_different_specs_give_different_images():
    assert not np.array_equal(pixels(render(SPEC)), pixels(render(sample_spec(42, "p4"))))


def test_replicates_have_the_right_shape_and_are_seeded():
    data = replicate_data(SPEC)
    assert len(data) == len(SPEC.compounds)
    assert data[0].shape == (len(SPEC.conc_molar), SPEC.replicates)
    assert np.array_equal(data[0], replicate_data(SPEC)[0])
    other = replace(SPEC, data_seed=SPEC.data_seed + 1)
    assert not np.array_equal(data[0], replicate_data(other)[0])


def test_outlier_shifts_exactly_one_replicate():
    plain = replace(SPEC, outlier=None)
    shifted = replace(SPEC, outlier=(0, 2, 30.0))
    diff = replicate_data(shifted)[0] - replicate_data(plain)[0]
    assert diff[2, 0] == pytest.approx(30.0) and np.count_nonzero(diff) == 1


def test_image_is_not_blank_and_matches_figsize():
    img = draw(SPEC)
    assert pixels(img).std() > 10
    # a legend placed below the axes may enlarge the canvas, never shrink it
    assert img.width >= SPEC.figsize[0] * 100 - 2 and img.height >= SPEC.figsize[1] * 100 - 2


def test_every_style_branch_renders():
    base = replace(SPEC, outlier=None)
    for changes in (
        {"error_bars": "none", "show_fit": False},
        {"error_bars": "sem", "grayscale": True},
        {"name_display": "title", "compounds": SPEC.compounds[:1]},
        {"unit": "M"},
        {"unit": "nM", "grid": True},
    ):
        assert pixels(draw(replace(base, **changes))).std() > 10


def test_degrade_is_deterministic_and_noop_when_disabled():
    img = draw(SPEC)
    assert degrade(img, 0, 0, 1) is img
    a, b = degrade(img, 0.8, 4.0, 5), degrade(img, 0.8, 4.0, 5)
    assert np.array_equal(pixels(a), pixels(b)) and not np.array_equal(pixels(a), pixels(img))


def test_save_image_chooses_format(tmp_path):
    img = draw(SPEC)
    assert save_image(img, tmp_path / "a", None).suffix == ".png"
    assert save_image(img, tmp_path / "b", 60).suffix == ".jpg"


def test_legend_never_covers_data():
    prefer_flipped = placed_outside = 0
    for i in range(200):
        spec = sample_spec(5, f"p{i}")
        if spec.name_display != "legend":
            continue
        pts = np.array([(x, y) for x in np.linspace(0, 1, 50) for y in np.linspace(0, 1, 50)])
        # a data cloud confined to the bottom-left 20%: no legend box reaches it, so the preference wins
        low_left = pts[(pts[:, 0] < 0.2) & (pts[:, 1] < 0.2)]
        assert choose_legend_corner(spec, low_left) == spec.legend_loc
        # data filling the preferred corner forces the other one; filling both forces "outside"
        x0, y0, x1, y1 = legend_box(spec, spec.legend_loc)
        blocker = np.array([[(x0 + x1) / 2, (y0 + y1) / 2]])
        other = "lower right" if spec.legend_loc == "upper left" else "upper left"
        assert choose_legend_corner(spec, blocker) == other
        prefer_flipped += 1
        ox0, oy0, ox1, oy1 = legend_box(spec, other)
        both = np.vstack([blocker, [[(ox0 + ox1) / 2, (oy0 + oy1) / 2]]])
        assert choose_legend_corner(spec, both) is None
        placed_outside += 1
    assert prefer_flipped > 50 and placed_outside > 50


def test_legend_outside_still_renders_in_full():
    spec = replace(SPEC, compounds=SPEC.compounds[:1], name_display="legend", legend_loc="upper left")
    assert pixels(draw(spec)).std() > 10
