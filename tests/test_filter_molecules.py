import pytest

from filter_molecules import evaluate

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"  # 13 heavy atoms
CHIRAL_AMIDE = "C[C@H](N)C(=O)Nc1ccccc1"  # 12 heavy atoms, one stereocentre
NITRO = "O=[N+]([O-])c1ccc(cc1)C(=O)NC"  # charged atoms, but net charge 0
# CHEMBL3991412: the garbled drawing we found in the visual check (min distance 0.21)
BRIDGED_OVERLAP = "C[C@H](O)C(=O)N(CCN1[C@@H]2CC[C@H]1C[C@@H](c1cccc(C(N)=O)c1)C2)Cc1c(F)cccc1F"


def test_accepts_aspirin():
    assert evaluate(ASPIRIN).reject_reason is None


def test_canonicalizes_different_spellings_identically():
    assert evaluate("OC(=O)c1ccccc1OC(C)=O").canonical == evaluate(ASPIRIN).canonical


def test_keeps_stereochemistry():
    assert "@" in evaluate(CHIRAL_AMIDE).canonical


def test_nitro_group_is_not_rejected_as_charged():
    assert evaluate(NITRO).reject_reason is None


@pytest.mark.parametrize(
    ("smiles", "reason"),
    [
        ("CCO", "heavy_atom_count"),  # too small
        ("C" * 45, "heavy_atom_count"),  # too big
        (ASPIRIN + ".Cl", "multiple_fragments"),  # salt
        ("not_a_smiles", "unparseable"),
        ("c1ccccc1C(=O)O[Fe]", "disallowed_element"),  # metal
        ("C[N+](C)(C)CCc1ccc(cc1)C(=O)OC", "net_charge"),  # quaternary ammonium
        ("CCOc1cc2ncnc(Nc3cccc([18F])c3)c2cc1OCC", "isotope_label"),  # radiotracer
        (BRIDGED_OVERLAP, "layout_overlap"),  # RDKit draws atoms on top of each other
    ],
)
def test_rejections(smiles, reason):
    assert evaluate(smiles).reject_reason == reason
