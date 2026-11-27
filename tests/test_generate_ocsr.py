from pathlib import Path

import pytest
from rdkit import Chem

from generate_ocsr import TASK, build, select
from rdkit_render import load_config

CFG = load_config(Path("data/configs/render.yaml"))
SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CCOc1ccc(cc1)C(=O)NCC",
    "O=C(NCc1ccccc1)c1ccncc1",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "COc1ccc(cc1)S(=O)(=O)N",
    "Cc1ccc(cc1)C(=O)Nc1ccccc1",
]


def fake_rows() -> list[dict]:
    rows = []
    for i, smi in enumerate(SMILES):
        rows.append(
            {"chembl_id": f"CHEMBL{i}", "smiles": smi, "scaffold": "c1ccccc1", "split": "train" if i < 4 else "val"}
        )
    return rows


def test_select_is_deterministic_and_ranks_train_examples():
    a = select(fake_rows(), "train", 3, seed=1)
    assert a == select(fake_rows(), "train", 3, seed=1)
    assert [r["train_rank"] for r in a] == [0, 1, 2]
    assert len({r["chembl_id"] for r in a}) == 3


def test_select_raises_when_asking_for_too_many():
    with pytest.raises(ValueError):
        select(fake_rows(), "val", 5, seed=1)


def test_select_leaves_val_unranked():
    assert all("train_rank" not in r for r in select(fake_rows(), "val", 2, seed=1))


def test_build_writes_images_and_valid_records(tmp_path):
    out = build(fake_rows(), CFG, {"train": 3, "val": 2}, tmp_path / "images" / "ocsr", tmp_path, workers=1)
    for split, records in out.items():
        for r in records:
            assert r["task"] == TASK
            assert (tmp_path / r["image_path"]).exists()
            assert r["metadata"]["split"] == split
            assert Chem.MolFromSmiles(r["answer"]) is not None
            assert r["metadata"]["style"]["width"] >= CFG.canvas_px[0]


def test_nested_subsets_and_reproducibility(tmp_path):
    first = build(fake_rows(), CFG, {"train": 4}, tmp_path / "a" / "images", tmp_path / "a", workers=1)["train"]
    second = build(fake_rows(), CFG, {"train": 4}, tmp_path / "b" / "images", tmp_path / "b", workers=2)["train"]
    assert first == second  # same records regardless of worker count
    assert {r["id"] for r in first if r["metadata"]["train_rank"] < 2} <= {r["id"] for r in first}
    ranks = sorted(r["metadata"]["train_rank"] for r in first)
    assert ranks == [0, 1, 2, 3]
