import pandas as pd
import pytest

from build_real_ocsr import canonical, clean_subset, is_in_scope, sample_rows, to_record

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"
BIG = "C" * 45  # 45 heavy atoms: beyond the training cap
SALT = ASPIRIN + ".Cl"


def table(smiles_list: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image_id": [f"img{i}" for i in range(len(smiles_list))],
            "image": [{"bytes": b"\x89PNG-fake"} for _ in smiles_list],
            "SMILES": smiles_list,
        }
    )


def test_unparseable_labels_are_dropped_and_counted():
    kept, dropped = clean_subset(table([ASPIRIN, "not_a_smiles"]), reference=set())
    assert [r["answer"] for r in kept] == [canonical(ASPIRIN)]
    assert dropped["unparseable_label"] == 1


def test_contaminated_molecules_are_dropped_even_without_stereo_match():
    reference = {canonical("CC(N)C(=O)Nc1ccccc1", isomeric=False)}
    kept, dropped = clean_subset(table(["C[C@H](N)C(=O)Nc1ccccc1", ASPIRIN]), reference)
    assert [r["answer"] for r in kept] == [canonical(ASPIRIN)]
    assert dropped["contaminated"] == 1


def test_out_of_scope_items_are_tagged_not_discarded():
    kept, _ = clean_subset(table([ASPIRIN, BIG, SALT]), reference=set())
    assert [r["in_scope"] for r in kept] == [True, False, False]


def test_in_scope_ignores_layout_rule():
    assert is_in_scope(ASPIRIN)
    assert not is_in_scope(BIG)


def test_sampling_is_deterministic_capped_and_sorted():
    kept, _ = clean_subset(table([f"{'C' * k}O" for k in range(11, 31)]), reference=set())
    a = sample_rows(kept, 5, seed=1, name="X")
    assert len(a) == 5 and a == sample_rows(kept, 5, seed=1, name="X")
    assert [r["image_id"] for r in a] == sorted(r["image_id"] for r in a)
    assert len(sample_rows(kept, None, seed=1, name="X")) == len(kept)


def test_record_writes_image_bytes_untouched(tmp_path):
    kept, _ = clean_subset(table([ASPIRIN]), reference=set())
    rec = to_record(kept[0], "USPTO", "src", tmp_path, tmp_path / "images")
    assert (tmp_path / rec["image_path"]).read_bytes() == b"\x89PNG-fake"
    assert rec["metadata"]["dataset"] == "real"


def test_unsafe_image_ids_are_rejected(tmp_path):
    kept, _ = clean_subset(table([ASPIRIN]), reference=set())
    kept[0]["image_id"] = "../evil"
    with pytest.raises(ValueError):
        to_record(kept[0], "USPTO", "src", tmp_path, tmp_path / "images")
