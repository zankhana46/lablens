from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from rdkit_render import load_config, render, rng_for, sample_style, save

CFG = load_config(Path("data/configs/render.yaml"))
ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
STEREO = "C[C@H]1C[C@H]2CSC(N)=N[C@@]2(c2nc(NC(=O)c3ccc(OC(F)(F)F)cn3)cs2)CO1"


def style_for(key: str):
    return sample_style(rng_for(CFG.seed, key), CFG)


def test_same_key_gives_same_style_and_different_key_differs():
    assert style_for("CHEMBL1") == style_for("CHEMBL1")
    assert style_for("CHEMBL1") != style_for("CHEMBL2")


def test_sampled_values_stay_inside_configured_ranges():
    for i in range(300):
        s = style_for(f"id{i}")
        assert CFG.canvas_px[0] <= s.width <= CFG.canvas_px[1]
        assert CFG.canvas_px[0] <= s.height <= CFG.canvas_px[1]
        assert CFG.bond_width[0] <= s.bond_width <= CFG.bond_width[1]
        assert 0 <= s.rotate <= 360
        assert s.jpeg_quality is None or CFG.jpeg_quality[0] <= s.jpeg_quality <= CFG.jpeg_quality[1]


def test_black_white_share_is_about_half():
    share = np.mean([style_for(f"id{i}").black_white for i in range(2000)])
    assert 0.45 < share < 0.55


def test_render_matches_canvas_size_and_is_not_blank():
    s = style_for("CHEMBL1")
    img = render(ASPIRIN, s)
    assert img.size == (s.width, s.height)
    assert np.asarray(img).min() < 100  # some dark pixels = something was drawn


def test_render_is_deterministic():
    s = style_for("CHEMBL1")
    assert np.array_equal(np.asarray(render(ASPIRIN, s)), np.asarray(render(ASPIRIN, s)))


def test_every_knob_renders_without_error_on_a_stereo_molecule():
    for i in range(40):
        render(STEREO, style_for(f"stereo{i}"))


def test_polar_hydrogens_change_the_picture():
    s = style_for("CHEMBL1")
    plain = np.asarray(render(ASPIRIN, s.__class__(**{**s.to_dict(), "polar_h": False, "noise_sigma": 0.0})))
    with_h = np.asarray(render(ASPIRIN, s.__class__(**{**s.to_dict(), "polar_h": True, "noise_sigma": 0.0})))
    assert plain.shape != with_h.shape or not np.array_equal(plain, with_h)


def test_unparseable_smiles_raises():
    with pytest.raises(ValueError):
        render("not_a_smiles", style_for("x"))


def test_save_extension_follows_jpeg_setting(tmp_path):
    img = Image.new("RGB", (10, 10), "white")
    s = style_for("CHEMBL1")
    jpg = save(img, tmp_path / "a", s.__class__(**{**s.to_dict(), "jpeg_quality": 50}))
    png = save(img, tmp_path / "b", s.__class__(**{**s.to_dict(), "jpeg_quality": None}))
    assert jpg.suffix == ".jpg" and png.suffix == ".png"
