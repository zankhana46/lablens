"""Build the real-world OCSR evaluation set from the downloaded benchmark tables.

EVALUATION ONLY (see download_real_ocsr.py). Steps per subset:
  1. canonicalize the ground-truth SMILES; drop the ones RDKit cannot parse;
  2. drop molecules that also appear in our ChEMBL pool (contamination check,
     ignoring stereochemistry, against the whole pool, not just the training set);
  3. tag each item `in_scope` (would it pass our training filter?) instead of
     discarding out-of-scope ones, so we can report both "all" and "in-scope";
  4. take a seeded sample (or everything, for the small hard JPO set).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

from filter_molecules import evaluate
from generate_ocsr import QUESTION, TASK

SEED = 42
SAMPLE_SIZES: dict[str, int | None] = {"USPTO": 250, "CLEF": 250, "JPO": None}  # None = keep all

RAW_DIR = Path("data/raw/ocsr_real")
DOWNLOAD_MANIFEST = RAW_DIR / "manifest.json"
POOL = Path("data/processed/molecules.jsonl")
DATA_ROOT = Path("data")
IMAGE_DIR = DATA_ROOT / "images" / "ocsr_real"
DATASET_DIR = DATA_ROOT / "datasets" / "ocsr_real"

SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def canonical(smiles: object, isomeric: bool = True) -> str | None:
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol, isomericSmiles=isomeric)


def is_in_scope(smiles: str) -> bool:
    """Would this molecule pass our training filter? Layout is ignored: it concerns our renderer."""
    return evaluate(smiles).reject_reason in (None, "layout_overlap")


def clean_subset(df: pd.DataFrame, reference: set[str]) -> tuple[list[dict], Counter]:
    """Return (usable rows, drop counts). `reference` holds stereo-free canonical SMILES to exclude."""
    kept: list[dict] = []
    dropped: Counter[str] = Counter()
    for image_id, image, original in zip(df["image_id"], df["image"], df["SMILES"], strict=True):
        answer = canonical(original)
        if answer is None:
            dropped["unparseable_label"] += 1
        elif canonical(original, isomeric=False) in reference:
            dropped["contaminated"] += 1
        else:
            kept.append(
                {
                    "image_id": image_id,
                    "image_bytes": image["bytes"],
                    "answer": answer,
                    "original_smiles": original,
                    "in_scope": is_in_scope(answer),
                    "heavy_atoms": Chem.MolFromSmiles(answer).GetNumHeavyAtoms(),
                }
            )
    return kept, dropped


def sample_rows(rows: list[dict], n: int | None, seed: int, name: str) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["image_id"])
    if n is None or n >= len(rows):
        return rows
    random.Random(f"{seed}:real:{name}").shuffle(rows)
    return sorted(rows[:n], key=lambda r: r["image_id"])


def to_record(row: dict, subset: str, source: str, data_root: Path, image_dir: Path) -> dict:
    if not SAFE_ID.match(row["image_id"]):
        raise ValueError(f"unsafe image id: {row['image_id']!r}")
    path = image_dir / subset / f"{row['image_id']}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(row["image_bytes"])  # byte-for-byte, no re-encoding
    return {
        "id": f"ocsr_real_{subset}_{row['image_id']}",
        "task": TASK,
        "image_path": path.relative_to(data_root).as_posix(),
        "question": QUESTION,
        "answer": row["answer"],
        "metadata": {
            "dataset": "real",
            "subset": subset,
            "image_id": row["image_id"],
            "original_source": source,
            "original_smiles": row["original_smiles"],
            "in_scope": row["in_scope"],
            "heavy_atoms": row["heavy_atoms"],
        },
    }


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    download = json.loads(DOWNLOAD_MANIFEST.read_text())
    reference = {canonical(json.loads(line)["smiles"], isomeric=False) for line in POOL.read_text().splitlines()}

    records: list[dict] = []
    report: dict[str, dict] = {}
    for subset, n in SAMPLE_SIZES.items():
        df = pd.read_parquet(RAW_DIR / f"{subset}.parquet")
        kept, dropped = clean_subset(df, reference)
        chosen = sample_rows(kept, n, SEED, subset)
        source = download["files"][subset]["original_source"]
        records += [to_record(r, subset, source, DATA_ROOT, IMAGE_DIR) for r in chosen]
        report[subset] = {
            "rows_in_table": len(df),
            "dropped": dict(dropped),
            "usable": len(kept),
            "selected": len(chosen),
            "selected_in_scope": sum(r["in_scope"] for r in chosen),
        }
        print(subset, report[subset])

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    path = DATASET_DIR / "test.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    manifest = {
        "task": TASK,
        "use": download["use"],
        "seed": SEED,
        "source_repo": download["repo"],
        "source_revision": download["revision"],
        "source_files_sha256": {k: v["sha256"] for k, v in download["files"].items()},
        "n": len(records),
        "n_in_scope": sum(r["metadata"]["in_scope"] for r in records),
        "per_subset": report,
        "jsonl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(records)} examples -> {path}")


if __name__ == "__main__":
    main()
