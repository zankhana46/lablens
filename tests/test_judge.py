import json
import math
from pathlib import Path

import pytest

from judge import (
    EXTRACT_INSTRUCTIONS,
    INSTRUCTIONS,
    UNSURE_BAND,
    build_extract_messages,
    build_messages,
    health,
    in_bounds,
    judge_tasks,
    parse_number,
    verdict_from_logits,
    word_ids,
)

FACT = {"key": "ratio", "statement": "States a ratio within a factor of 2", "truth": "9x", "accepted": "4.5x to 18x"}
RECORDS = [
    {"id": "a", "question": "qa", "metadata": {"facts": [FACT, {**FACT, "key": "other", "accepted": None}]}},
    {"id": "b", "question": "qb", "metadata": {"facts": [FACT]}},
]


def test_messages_put_rules_first_and_include_range_only_when_given():
    m = build_messages("Q?", "  An answer.  ", FACT)
    assert m[0] == {"role": "system", "content": INSTRUCTIONS} and m[1]["role"] == "user"
    text = m[1]["content"]
    assert "ANSWER: An answer." in text and "TRUE VALUE: 9x" in text and "ACCEPTED RANGE: 4.5x to 18x" in text
    assert "ACCEPTED RANGE" not in build_messages("Q?", "A", {**FACT, "accepted": None})[1]["content"]


def test_the_rules_state_the_conventions_the_human_labelers_used():
    for phrase in ("inclusive", "power of ten", "hedges", "Ignore other mistakes", "exactly one word"):
        assert phrase in INSTRUCTIONS


def test_verdict_is_a_probability_and_stable_at_extremes():
    assert verdict_from_logits(0.0, 0.0) == (0.5, False)  # a tie is not a yes
    p, v = verdict_from_logits(-1.0, -3.0)
    assert v and p == pytest.approx(1 / (1 + math.exp(-2)))
    assert verdict_from_logits(1000.0, -1000.0) == (1.0, True)
    assert verdict_from_logits(-1000.0, 1000.0) == (0.0, False)


def test_one_task_per_fact_in_dataset_order_and_id_filter():
    outputs = {"a": "x", "b": "y"}
    tasks = judge_tasks(RECORDS, outputs)
    assert [(t["id"], t["key"]) for t in tasks] == [("a", "ratio"), ("a", "other"), ("b", "ratio")]
    assert [t["id"] for t in judge_tasks(RECORDS, outputs, {"b"})] == ["b"]


def test_missing_model_output_is_an_error():
    with pytest.raises(ValueError, match="no model output for b"):
        judge_tasks(RECORDS, {"a": "x"})


def test_word_ids_keeps_only_single_token_variants():
    class Tok:  # mirrors the real Phi-3.5 tokenizer: leading-space variants split into ['_', '_Yes']
        table = {"Yes": [3869], "\u2581Yes": [29871, 3869], " Yes": [29871, 3869], "YES": [22483]}

        def encode(self, w, add_special_tokens):
            return self.table[w]

    assert word_ids(Tok(), ("Yes", "\u2581Yes", " Yes", "YES")) == [3869, 22483]


def test_word_ids_fails_loudly_when_no_variant_is_a_single_token():
    class Tok:
        def encode(self, w, add_special_tokens):
            return [1, 2]

    with pytest.raises(RuntimeError, match="single token"):
        word_ids(Tok(), ("Yes",))


def test_health_counts_low_confidence_verdicts():
    rows = [{"p_yes": 0.99, "verdict": True}, {"p_yes": 0.5, "verdict": False}, {"p_yes": 0.01, "verdict": False}]
    assert health(rows) == {
        "n": 3,
        "yes_rate": pytest.approx(1 / 3, abs=1e-4),
        "low_confidence": 1,
        "numeric_facts": 0,
        "numeric_unread": 0,
    }
    numeric = [{"p_yes": 1.0, "verdict": True, "extracted": 10.0}, {"p_yes": 0.0, "verdict": False, "extracted": None}]
    assert health(numeric)["numeric_facts"] == 2 and health(numeric)["numeric_unread"] == 1
    assert UNSURE_BAND[0] < 0.5 < UNSURE_BAND[1]


def test_every_fact_of_the_real_dataset_gets_a_prompt():
    path = Path("data/datasets/free_text/test.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    tasks = judge_tasks(records, {r["id"]: "answer" for r in records})
    assert len(tasks) == sum(len(r["metadata"]["facts"]) for r in records) == 380


@pytest.mark.parametrize(
    ("text", "expected"),
    [("10", 10.0), (" about 12.5x ", 12.5), ("80%", 80.0), ("1,000", 1000.0), ("1e-5", 1e-5), ("-3", -3.0)],
)
def test_parse_number_reads_a_single_number(text, expected):
    assert parse_number(text) == expected


@pytest.mark.parametrize("text", ["NONE", "", "no number here", "5 to 10", "5, 10", "10 or 20"])
def test_parse_number_treats_absent_or_hedged_answers_as_unread(text):
    assert parse_number(text) is None


def test_bounds_are_inclusive_at_both_ends():
    assert in_bounds(2.0, (2.0, 8.0)) and in_bounds(8.0, (2.0, 8.0)) and in_bounds(5.0, (2.0, 8.0))
    assert not in_bounds(1.99, (2.0, 8.0)) and not in_bounds(8.01, (2.0, 8.0))
    assert in_bounds(7.94, (3.97 * 2 / 2, 3.97 * 2))  # float arithmetic at the edge


def test_numeric_facts_get_an_extraction_task_and_the_others_do_not():
    numeric = {**FACT, "bounds": [4.5, 18.0], "quantity": "the ratio, as a plain number"}
    records = [
        {"id": "a", "question": "q", "metadata": {"facts": [numeric, {**FACT, "key": "other", "accepted": None}]}}
    ]
    t = judge_tasks(records, {"a": "10 times"})
    assert t[0]["bounds"] == (4.5, 18.0) and "extract_messages" in t[0]
    assert "bounds" not in t[1] and "extract_messages" not in t[1]
    m = build_extract_messages("  10 times  ", numeric)
    assert m[0] == {"role": "system", "content": EXTRACT_INSTRUCTIONS}
    assert "ANSWER: 10 times" in m[1]["content"] and "QUANTITY: the ratio" in m[1]["content"]
    assert (
        "ACCEPTED" not in m[1]["content"] and "TRUE VALUE" not in m[1]["content"]
    )  # the reader never sees the answer key


def test_real_dataset_bounds_match_the_accepted_text_humans_labeled_against():
    import re

    path = Path("data/datasets/free_text/test.jsonl")
    n = 0
    for line in path.read_text().splitlines():
        for f in json.loads(line)["metadata"]["facts"]:
            if f["key"] in ("ratio", "top_plateau"):
                n += 1
                shown = [float(x) for x in re.findall(r"\d+\.?\d*", f["accepted"])]
                assert shown == pytest.approx(f["bounds"], rel=0.01) and f["quantity"]
            else:
                assert "bounds" not in f
    assert n == 80
