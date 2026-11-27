"""Filter the raw ChEMBL pool down to molecules that render cleanly and are drug-like.

Every cutoff is a named constant so it is easy to find, defend and change.
Stereochemistry is deliberately KEPT: it makes the task realistic and gives us
something hard to measure later.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor

RDLogger.DisableLog("rdApp.*")  # RDKit is noisy about unparseable SMILES; we count them instead

MIN_HEAVY_ATOMS = 10
MAX_HEAVY_ATOMS = 40  # lowered from 50: shorter SMILES, smaller images, cheaper training
# atomic numbers: H, C, N, O, F, P, S, Cl, Br
ALLOWED_ELEMENTS = frozenset({1, 6, 7, 8, 9, 15, 16, 17, 35})

# Smallest allowed distance between any two atoms in RDKit's 2D layout, in bond
# lengths (clean drawings sit at ~1.0). Below this, atoms overlap and the picture
# is unreadable. 0.5 drops ~1.5% of molecules (measured on a 6000-molecule sample).
MIN_ATOM_DISTANCE = 0.5

PAGES_DIR = Path("data/raw/chembl_pages")
OUT_PATH = Path("data/processed/molecules.jsonl")


@dataclass(frozen=True)
class FilterResult:
    canonical: str | None  # canonical isomeric SMILES if accepted
    reject_reason: str | None  # None if accepted


def reject(reason: str) -> FilterResult:
    return FilterResult(None, reason)


def min_atom_distance(mol: Chem.Mol) -> float:
    """Smallest distance between any two atoms in the default 2D layout, in bond lengths."""
    mol = Chem.Mol(mol)  # copy: computing coordinates must not modify the caller's molecule
    rdDepictor.Compute2DCoords(mol)
    xy = mol.GetConformer().GetPositions()[:, :2]
    bond_len = np.median([np.linalg.norm(xy[b.GetBeginAtomIdx()] - xy[b.GetEndAtomIdx()]) for b in mol.GetBonds()])
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(dist.min() / bond_len)


def evaluate(smiles: str) -> FilterResult:
    """Decide whether one SMILES passes all filters; say why if not."""
    if "." in smiles:  # salts / mixtures show as disconnected pieces
        return reject("multiple_fragments")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return reject("unparseable")
    if not MIN_HEAVY_ATOMS <= mol.GetNumHeavyAtoms() <= MAX_HEAVY_ATOMS:
        return reject("heavy_atom_count")
    if any(atom.GetAtomicNum() not in ALLOWED_ELEMENTS for atom in mol.GetAtoms()):
        return reject("disallowed_element")
    if Chem.GetFormalCharge(mol) != 0:  # nitro groups pass: +1 and -1 cancel
        return reject("net_charge")
    if any(atom.GetIsotope() for atom in mol.GetAtoms()):  # radiolabels like [18F], [3H]
        return reject("isotope_label")
    if min_atom_distance(mol) < MIN_ATOM_DISTANCE:  # last: the most expensive check
        return reject("layout_overlap")
    return FilterResult(Chem.MolToSmiles(mol, isomericSmiles=True), None)


def main() -> None:
    rejected: Counter[str] = Counter()
    seen: set[str] = set()
    kept: list[dict] = []
    total = 0
    for page in sorted(PAGES_DIR.glob("page_*.json")):  # sorted => deterministic output
        for row in json.loads(page.read_text()):
            total += 1
            result = evaluate(row["smiles"])
            if result.canonical is None:
                rejected[result.reject_reason] += 1
            elif result.canonical in seen:
                rejected["duplicate"] += 1
            else:
                seen.add(result.canonical)
                # explicit fields: cached pages fetched earlier still carry heavy_atoms
                kept.append({"chembl_id": row["chembl_id"], "smiles": result.canonical, "mw": row["mw"]})

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("".join(json.dumps(r) + "\n" for r in kept))
    print(f"read {total}, kept {len(kept)} -> {OUT_PATH}")
    for reason, count in rejected.most_common():
        print(f"  rejected {count:6d}  {reason}")


if __name__ == "__main__":
    main()
