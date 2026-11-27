from collections import Counter

from split import BIG_GROUP_THRESHOLD, assign_splits, scaffold_of


def make_sizes() -> dict[str, int]:
    """1 empty scaffold, 3 big groups, 2000 small groups of 1-5 molecules."""
    sizes = {"": 80, "BIG_A": 500, "BIG_B": 120, "BIG_C": BIG_GROUP_THRESHOLD + 1}
    sizes.update({f"small_{i}": 1 + i % 5 for i in range(2000)})
    return sizes


def test_scaffold_strips_side_chains():
    assert scaffold_of("CCc1ccccc1") == "c1ccccc1"


def test_acyclic_molecule_has_empty_scaffold():
    assert scaffold_of("CCCCCCCCCCNC(=O)CC") == ""


def test_stereo_variants_share_one_scaffold():
    assert scaffold_of("C[C@H]1CCCCN1C(=O)c1ccccc1") == scaffold_of("CC1CCCCN1C(=O)c1ccccc1")


def test_every_scaffold_gets_exactly_one_split():
    sizes = make_sizes()
    assert set(assign_splits(sizes)) == set(sizes)


def test_big_groups_and_empty_scaffold_go_to_train():
    result = assign_splits(make_sizes())
    for name in ("", "BIG_A", "BIG_B", "BIG_C"):
        assert result[name] == "train"


def test_same_seed_is_deterministic_and_other_seed_differs():
    sizes = make_sizes()
    assert assign_splits(sizes, seed=1) == assign_splits(sizes, seed=1)
    assert assign_splits(sizes, seed=1) != assign_splits(sizes, seed=2)


def test_input_order_does_not_change_the_result():
    sizes = make_sizes()
    reordered = dict(reversed(list(sizes.items())))
    assert assign_splits(sizes) == assign_splits(reordered)


def test_fractions_are_close_to_targets():
    sizes = make_sizes()
    result = assign_splits(sizes)
    counts: Counter[str] = Counter()
    for scaffold, split in result.items():
        counts[split] += sizes[scaffold]
    total = sum(counts.values())
    assert abs(counts["val"] / total - 0.05) < 0.01
    assert abs(counts["test"] / total - 0.05) < 0.01
