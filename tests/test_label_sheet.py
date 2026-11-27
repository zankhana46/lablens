import json
from collections import Counter

import pytest

from label_sheet import build_page, content_key, embed_json, select_ids, sheet_items

RECORDS = [
    {
        "id": f"{t}_{i}",
        "image_path": f"images/{t}_{i}.png",
        "question": f"q {t} {i}",
        "metadata": {
            "question_type": t,
            "facts": [{"key": "k", "statement": "s", "truth": "T", "accepted": None, "extra": "x"}],
        },
    }
    for t in ("a", "b", "c")
    for i in range(20)
]
OUTPUTS = {r["id"]: f"answer {r['id']}" for r in RECORDS}


def test_selection_is_balanced_deterministic_and_unique():
    ids = select_ids(RECORDS, 5, seed=1)
    assert len(ids) == len(set(ids)) == 15
    assert Counter(i.split("_")[0] for i in ids) == {"a": 5, "b": 5, "c": 5}
    assert ids == select_ids(RECORDS, 5, seed=1)
    assert ids != select_ids(RECORDS, 5, seed=2)


def test_selection_mixes_question_types_instead_of_grouping_them():
    ids = select_ids(RECORDS, 5, seed=1)
    assert [i.split("_")[0] for i in ids] != sorted(i.split("_")[0] for i in ids)


def test_too_few_items_is_an_error():
    with pytest.raises(ValueError, match="only 20"):
        select_ids(RECORDS, 25, seed=1)


def test_sheet_items_carry_only_what_a_labeler_needs():
    items = sheet_items(RECORDS, OUTPUTS, ["a_3"], "../data")
    assert items == [
        {
            "id": "a_3",
            "image": "../data/images/a_3.png",
            "question": "q a 3",
            "answer": "answer a_3",
            "facts": [{"key": "k", "statement": "s", "truth": "T", "accepted": None}],
        }
    ]


def test_missing_model_output_is_an_error():
    with pytest.raises(ValueError, match="no model output"):
        sheet_items(RECORDS, {}, ["a_3"], "../data")


def test_embedded_json_cannot_close_the_script_tag_and_still_round_trips():
    original = {"answer": "</script><script>alert(1)</script> <!-- x -->"}
    text = embed_json(original)
    assert "</" not in text and "<!--" not in text
    assert json.loads(text) == original  # what the browser's JSON.parse will see


def test_page_embeds_every_selected_item_and_valid_json():
    items = sheet_items(RECORDS, OUTPUTS, ["a_1", "b_2"], "../data")
    page = build_page(items)
    start = page.index('type="application/json">') + len('type="application/json">')
    data = json.loads(page[start : page.index("</script>", start)])
    assert [i["id"] for i in data] == ["a_1", "b_2"]
    assert "__DATA__" not in page


def test_saved_browser_labels_are_keyed_to_the_sheet_content():
    a = sheet_items(RECORDS, OUTPUTS, ["a_1"], "../data")
    changed = [{**a[0], "facts": [{**a[0]["facts"][0], "accepted": "2x to 8x"}]}]
    assert content_key(a) == content_key(sheet_items(RECORDS, OUTPUTS, ["a_1"], "../data"))
    assert content_key(a) != content_key(changed)  # new accepted range -> a fresh, empty label store
    assert f"lablens-labels-{content_key(a)}" in build_page(a) and "__KEY__" not in build_page(a)
