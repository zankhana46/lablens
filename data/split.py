"""Split molecules into train/val/test by Bemis-Murcko scaffold.

Whole scaffold groups go to one split, so the test set contains ring systems the
model never saw in training. Rules (agreed up front, not tuned on results):
  * groups larger than BIG_GROUP_THRESHOLD go to train, so test is not dominated
    by a few huge scaffolds like benzene;
  * the empty scaffold (acyclic molecules) is treated as a big group -> train;
  * every other group is assigned by a seeded shuffle, filling val then test
    until each reaches its quota.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

SEED = 42
VAL_FRACTION = 0.05
TEST_FRACTION = 0.05  # train gets the rest (~90%)
BIG_GROUP_THRESHOLD = 50

IN_PATH = Path("data/processed/molecules.jsonl")
OUT_PATH = Path("data/processed/molecules_split.jsonl")


def scaffold_of(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES ('' for molecules with no rings).

    Chirality is excluded on purpose: the same ring system with and without
    stereo marks is one chemotype and must not be split across train and test.
    """
    mol = Chem.MolFromSmiles(smiles)
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def assign_splits(group_sizes: dict[str, int], seed: int = SEED) -> dict[str, str]:
    """Map each scaffold to 'train', 'val' or 'test' given its molecule count."""
    total = sum(group_sizes.values())
    val_quota = VAL_FRACTION * total
    test_quota = TEST_FRACTION * total

    assignment: dict[str, str] = {}
    candidates: list[str] = []
    for scaffold, size in group_sizes.items():
        if scaffold == "" or size > BIG_GROUP_THRESHOLD:
            assignment[scaffold] = "train"
        else:
            candidates.append(scaffold)

    candidates.sort()  # fixed order first, so the shuffle depends only on the seed
    random.Random(seed).shuffle(candidates)

    val_count = test_count = 0
    for scaffold in candidates:
        size = group_sizes[scaffold]
        if val_count < val_quota:
            assignment[scaffold] = "val"
            val_count += size
        elif test_count < test_quota:
            assignment[scaffold] = "test"
            test_count += size
        else:
            assignment[scaffold] = "train"
    return assignment


def main() -> None:
    RDLogger.DisableLog("rdApp.*")
    rows = [json.loads(line) for line in IN_PATH.read_text().splitlines()]
    for row in rows:
        row["scaffold"] = scaffold_of(row["smiles"])

    sizes: dict[str, int] = defaultdict(int)
    for row in rows:
        sizes[row["scaffold"]] += 1
    assignment = assign_splits(dict(sizes))

    for row in rows:
        row["split"] = assignment[row["scaffold"]]

    # Safety net: no scaffold may appear in more than one split.
    seen: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        seen[row["scaffold"]].add(row["split"])
    assert all(len(s) == 1 for s in seen.values()), "scaffold leaked across splits"

    OUT_PATH.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for split in ("train", "val", "test"):
        n = sum(r["split"] == split for r in rows)
        n_scaf = len({r["scaffold"] for r in rows if r["split"] == split})
        print(f"{split:5s} {n:6d} molecules ({100 * n / len(rows):.1f}%), {n_scaf} scaffolds")
    print(f"-> {OUT_PATH}")


if __name__ == "__main__":
    main()
