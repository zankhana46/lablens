import json
import zipfile
from pathlib import Path

import pytest

import pack_train
from pack_train import head, pack


def make_data(root: Path, n: int = 12) -> None:
    for task, folder in pack_train.TASKS.items():
        d = root / folder
        d.mkdir(parents=True)
        for split, count in (("train", n), ("val", 5)):
            rows = [
                {
                    "id": f"{task}_{split}_{i}",
                    "image_path": f"images/{task}/{split}/{i}.png",
                    "metadata": {"train_rank": i},
                }
                for i in range(count)
            ]
            (d / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            for r in rows:
                p = root / r["image_path"]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x")


def test_head_is_the_same_prefix_the_trainer_selects():
    rows = [{"id": f"r{i}", "metadata": {"train_rank": 5 - i}} for i in range(6)]
    assert [r["id"] for r in head(rows, 2)] == ["r5", "r4"]
    with pytest.raises(ValueError, match="only 6"):
        head(rows, 7)


def test_pack_has_only_data_the_needed_images_and_a_manifest(tmp_path):
    root = tmp_path / "data"
    make_data(root)
    (root / "images" / "ocsr" / "train").mkdir(parents=True, exist_ok=True)
    (root / "images" / "ocsr" / "train" / "unused.png").write_bytes(b"x")
    out = tmp_path / "pack.zip"
    manifest = pack(root, out, n_train=4, n_val=2)
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert "pack_manifest.json" in names and not any(n.endswith(".py") for n in names)
        assert "data/datasets/ocsr/train.jsonl" in names and "data/datasets/dose_response/val.jsonl" in names
        assert not any("unused" in n for n in names)
        rows = [json.loads(line) for line in z.read("data/datasets/ocsr/train.jsonl").decode().splitlines()]
        assert [r["metadata"]["train_rank"] for r in rows] == [0, 1, 2, 3]
        assert len([n for n in names if n.endswith(".png")]) == manifest["images"] == 2 * (4 + 2)
    assert manifest["tasks"]["ocsr"]["train_rows"] == 4


def test_a_missing_image_is_an_error_not_a_silently_smaller_pack(tmp_path):
    root = tmp_path / "data"
    make_data(root)
    (root / "images" / "ocsr" / "train" / "1.png").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        pack(root, tmp_path / "p.zip", n_train=4, n_val=2)
