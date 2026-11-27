"""Generate the Task A dataset: molecule image -> canonical SMILES.

Reads the scaffold-split molecule list, renders each selected molecule in a
random (but seeded) style, and writes one JSONL per split plus a manifest.

Training subsets are nested: examples carry `train_rank`, and the 10% / 30% /
100% sets are simply rank < 10% / 30% / 100% of the total.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from rdkit_render import RenderConfig, load_config, render, rng_for, sample_style, save

TASK = "image_to_smiles"
QUESTION = "Task: image_to_smiles. Read the chemical structure in the image and answer with its SMILES string only."

MOLECULES = Path("data/processed/molecules_split.jsonl")
RENDER_CONFIG = Path("data/configs/render.yaml")
CHEMBL_MANIFEST = Path("data/raw/chembl_manifest.json")
DATA_ROOT = Path("data")
IMAGE_DIR = DATA_ROOT / "images" / "ocsr"
DATASET_DIR = DATA_ROOT / "datasets" / "ocsr"


def select(rows: list[dict], split: str, n: int, seed: int) -> list[dict]:
    """Seeded sample of n molecules from one split, in a stable order."""
    pool = sorted((r for r in rows if r["split"] == split), key=lambda r: r["chembl_id"])
    if n > len(pool):
        raise ValueError(f"asked for {n} {split} molecules but only {len(pool)} exist")
    random.Random(f"{seed}:select:{split}").shuffle(pool)
    chosen = pool[:n]
    if split == "train":  # position in this shuffled list defines the nested subsets
        chosen = [{**r, "train_rank": i} for i, r in enumerate(chosen)]
    return chosen


def make_example(row: dict, cfg: RenderConfig, image_dir: Path, data_root: Path) -> dict:
    """Render one molecule, save its image, and return its dataset record."""
    style = sample_style(rng_for(cfg.seed, row["chembl_id"]), cfg)
    path = save(render(row["smiles"], style), image_dir / row["split"] / row["chembl_id"], style)
    return {
        "id": f"ocsr_{row['chembl_id']}",
        "task": TASK,
        "image_path": path.relative_to(data_root).as_posix(),
        "question": QUESTION,
        "answer": row["smiles"],
        "metadata": {
            "chembl_id": row["chembl_id"],
            "scaffold": row["scaffold"],
            "split": row["split"],
            "train_rank": row.get("train_rank"),
            "style": style.to_dict(),
        },
    }


def build(
    rows: list[dict], cfg: RenderConfig, sizes: dict[str, int], image_dir: Path, data_root: Path, workers: int
) -> dict[str, list[dict]]:
    work = partial(make_example, cfg=cfg, image_dir=image_dir, data_root=data_root)
    out: dict[str, list[dict]] = {}
    for split, n in sizes.items():
        chosen = select(rows, split, n, cfg.seed)
        if workers == 1:
            out[split] = [work(r) for r in chosen]
        else:
            with Pool(workers) as pool:
                out[split] = pool.map(work, chosen, chunksize=50)
        print(f"{split}: {len(out[split])} examples")
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(records: dict[str, list[dict]], dataset_dir: Path, data_root: Path, cfg_path: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "task": TASK,
        "seed": load_config(cfg_path).seed,
        "render_config_sha256": sha256_file(cfg_path),
        "chembl_release": json.loads(CHEMBL_MANIFEST.read_text())["release"] if CHEMBL_MANIFEST.exists() else None,
        "splits": {},
    }
    for split, recs in records.items():
        path = dataset_dir / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        image_hashes = hashlib.sha256()
        for r in sorted(recs, key=lambda r: r["id"]):
            image_hashes.update(sha256_file(data_root / r["image_path"]).encode())
        manifest["splits"][split] = {
            "n": len(recs),
            "jsonl_sha256": sha256_file(path),
            "images_sha256": image_hashes.hexdigest(),  # may differ across Pillow versions
        }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {dataset_dir}/ (train/val/test .jsonl + manifest.json)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train", type=int, default=30_000)
    parser.add_argument("--n-val", type=int, default=1_000)
    parser.add_argument("--n-test", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DATA_ROOT, help="root for images/ and datasets/")
    args = parser.parse_args()

    cfg = load_config(RENDER_CONFIG)
    rows = [json.loads(line) for line in MOLECULES.read_text().splitlines()]
    sizes = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    records = build(rows, cfg, sizes, args.out / "images" / "ocsr", args.out, args.workers)
    write_dataset(records, args.out / "datasets" / "ocsr", args.out, RENDER_CONFIG)


if __name__ == "__main__":
    main()
