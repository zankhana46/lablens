import json
import zipfile

import pytest

from pack_eval import files_for, pack


def make_dataset(root, name="toy", images=("images/a.png", "images/b.png", "images/a.png")):
    folder = root / "datasets" / name
    folder.mkdir(parents=True)
    rows = [{"id": f"r{i}", "image_path": p} for i, p in enumerate(images)]
    (folder / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "manifest.json").write_text("{}")
    for p in set(images):
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(b"png:" + p.encode())
    return f"datasets/{name}/test.jsonl"


def test_pack_contains_dataset_manifest_and_each_image_once(tmp_path):
    root = tmp_path / "data"
    ds = make_dataset(root)
    out = tmp_path / "build" / "pack.zip"
    n, _ = pack([ds], root, out)
    with zipfile.ZipFile(out) as z:
        names = sorted(z.namelist())
        assert names == [
            "data/datasets/toy/manifest.json",
            "data/datasets/toy/test.jsonl",
            "data/images/a.png",
            "data/images/b.png",
        ]
        assert z.read("data/images/a.png") == b"png:images/a.png"
    assert n == 4


def test_unreferenced_images_are_left_out(tmp_path):
    root = tmp_path / "data"
    ds = make_dataset(root)
    (root / "images" / "unused.png").write_bytes(b"x")
    pack([ds], root, tmp_path / "p.zip")
    assert not any("unused" in n for n in zipfile.ZipFile(tmp_path / "p.zip").namelist())


def test_missing_image_is_an_error_not_a_silently_smaller_pack(tmp_path):
    root = tmp_path / "data"
    ds = make_dataset(root)
    (root / "images" / "b.png").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        files_for(root / ds, root)


def test_two_datasets_share_one_zip(tmp_path):
    root = tmp_path / "data"
    one = make_dataset(root, "one", ("images/x.png",))
    two = make_dataset(root, "two", ("images/y.png",))
    n, _ = pack([one, two], root, tmp_path / "p.zip")
    assert n == 6
