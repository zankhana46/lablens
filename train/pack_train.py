"""Zip the DATA a Kaggle training run needs: a prefix of each training set, the validation head, the images.
(The scripts travel separately in a tiny code pack, `make pack-code`, because they change often and data does not.)

    uv run python train/pack_train.py            # -> build/train_pack.zip

Training subsets are nested prefixes (first N by train_rank), so packing the first 8,000 examples once covers every
smaller run too. The zip keeps the data/ layout for datasets and images. Training images are synthetic
(RDKit drawings, simulated plots), but keep the Kaggle dataset private anyway.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

DATA_ROOT = Path("data")
TASKS = {"ocsr": "datasets/ocsr", "dose_response": "datasets/dose_response"}
DEFAULT_TRAIN, DEFAULT_VAL = 8000, 200
DEFAULT_OUT = Path("build/train_pack.zip")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def head(records: list[dict], n: int) -> list[dict]:
    """First n records by train_rank (then id), the same order train_qlora.py uses."""
    ordered = sorted(records, key=lambda r: (r["metadata"].get("train_rank", 0), r["id"]))
    if n > len(ordered):
        raise ValueError(f"asked for {n} records but only {len(ordered)} exist")
    return ordered[:n]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(data_root: Path, out: Path, n_train: int, n_val: int) -> dict:
    """Write the zip; return its manifest (also stored inside as pack_manifest.json)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"n_train_per_task": n_train, "n_val_per_task": n_val, "tasks": {}}
    images: set[str] = set()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for task, folder in TASKS.items():
            train_path, val_path = data_root / folder / "train.jsonl", data_root / folder / "val.jsonl"
            train, val = head(read_jsonl(train_path), n_train), head(read_jsonl(val_path), n_val)
            for rows, split in ((train, "train"), (val, "val")):
                z.writestr(f"data/{folder}/{split}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
            images |= {r["image_path"] for r in train + val}
            manifest["tasks"][task] = {
                "source_train_sha256": sha256_file(train_path),
                "source_val_sha256": sha256_file(val_path),
                "train_rows": len(train),
                "val_rows": len(val),
            }
        missing = [i for i in sorted(images) if not (data_root / i).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[:3]}")
        for image in sorted(images):
            z.write(data_root / image, f"data/{image}")
        manifest["images"] = len(images)
        z.writestr("pack_manifest.json", json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--n-train", type=int, default=DEFAULT_TRAIN, help="examples per task")
    parser.add_argument("--n-val", type=int, default=DEFAULT_VAL)
    args = parser.parse_args()
    m = pack(args.data_root, args.out, args.n_train, args.n_val)
    print(f"{args.out}: {m['images']} images, {args.out.stat().st_size / 1e6:.0f} MB")
    for task, info in m["tasks"].items():
        print(f"  {task}: {info['train_rows']} train, {info['val_rows']} val")


if __name__ == "__main__":
    main()
