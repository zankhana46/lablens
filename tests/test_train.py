import argparse
import re
from pathlib import Path

import pytest

from train_qlora import (
    ASSISTANT_MARKER,
    IGNORE,
    LORA_TARGET_REGEX,
    build_messages,
    find_last,
    make_labels,
    optimizer_steps,
    select_examples,
    training_arguments,
)

MARKER = [10, 11, 12]  # stands in for <|im_start|> assistant \n
END = 99


def rec(i: int, rank: int | None) -> dict:
    return {"id": f"r{i}", "metadata": {"train_rank": rank} if rank is not None else {}}


def test_selection_takes_the_first_n_by_rank_and_subsets_are_nested():
    records = [rec(0, 3), rec(1, 0), rec(2, 2), rec(3, 1)]
    two, three = select_examples(records, 2), select_examples(records, 3)
    assert [r["id"] for r in two] == ["r1", "r3"]
    assert [r["id"] for r in three][:2] == [r["id"] for r in two]
    assert [r["id"] for r in select_examples(records, None)] == ["r1", "r3", "r2", "r0"]


def test_two_questions_of_one_plot_stay_together_and_asking_for_too_many_is_an_error():
    records = [{"id": f"p{p}_q{q}", "metadata": {"train_rank": p}} for p in range(3) for q in range(2)]
    assert [r["id"] for r in select_examples(records, 4)] == ["p0_q0", "p0_q1", "p1_q0", "p1_q1"]
    with pytest.raises(ValueError, match="only 6"):
        select_examples(records, 7)


def test_messages_are_the_inference_prompt_plus_an_assistant_turn_only_for_training():
    q = build_messages(Path("img.png"), "Q?")
    t = build_messages(Path("img.png"), "Q?", "A")
    assert t[0] == q[0] and len(q) == 1 and len(t) == 2
    assert q[0]["content"] == [{"type": "image", "path": "img.png"}, {"type": "text", "text": "Q?"}]
    assert t[1] == {"role": "assistant", "content": [{"type": "text", "text": "A"}]}


def test_find_last():
    assert find_last([1, 2, 3, 2, 3], [2, 3]) == 3
    assert find_last([1, 2, 3], [4]) is None and find_last([1], [1, 2]) is None


def test_labels_train_only_on_the_answer_and_its_end_token():
    # prompt tokens, marker, answer 7 8, <|im_end|>, trailing newline, 2 pad tokens
    ids = [1, 2, 3, *MARKER, 7, 8, END, 5, 0, 0]
    mask = [1] * 9 + [1] + [0, 0]
    labels = make_labels(ids, mask, MARKER, END)
    assert labels == [IGNORE] * 6 + [7, 8, END] + [IGNORE] * 3
    assert len(labels) == len(ids)


def test_a_marker_repeated_in_the_prompt_does_not_confuse_the_answer_start():
    ids = [*MARKER, 4, 4, *MARKER, 7, END, 5]
    labels = make_labels(ids, [1] * len(ids), MARKER, END)
    assert labels[: 3 + 2 + 3] == [IGNORE] * 8 and labels[8:10] == [7, END]


def test_a_row_without_an_answer_is_an_error_not_silently_all_ignored():
    with pytest.raises(ValueError, match="marker"):
        make_labels([1, 2, END], [1, 1, 1], MARKER, END)
    with pytest.raises(ValueError, match="end-of-turn"):
        make_labels([1, *MARKER, 7, 8], [1] * 6, MARKER, END)


def test_the_assistant_marker_text_matches_the_qwen_template():
    assert ASSISTANT_MARKER == "<|im_start|>assistant\n"


NAMES = [
    f"model.language_model.layers.{i}.{m}"
    for i in (0, 35)
    for m in (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
]
NOT_TARGETED = [
    "model.visual.blocks.0.attn.qkv",
    "model.visual.blocks.0.attn.proj",
    "model.visual.blocks.0.mlp.gate_proj",
    "model.visual.blocks.5.mlp.up_proj",
    "model.visual.blocks.5.mlp.down_proj",
    "model.visual.merger.mlp.0",
    "lm_head",
    "model.language_model.embed_tokens",
    "model.language_model.layers.0.input_layernorm",
]


def test_lora_targets_every_language_projection_and_nothing_in_the_vision_tower():
    assert all(re.match(LORA_TARGET_REGEX, n) for n in NAMES)
    assert not any(re.match(LORA_TARGET_REGEX, n) for n in NOT_TARGETED)


def test_optimizer_step_math():
    assert optimizer_steps(1000, 2, 8, 1.0) == 63  # ceil(500 batches / 8)
    assert optimizer_steps(1000, 2, 8, 2.0) == 125
    assert optimizer_steps(3, 4, 8, 1.0) == 1


def args(**kw) -> argparse.Namespace:
    base = dict(
        batch_size=2,
        grad_accum=8,
        learning_rate=2e-4,
        warmup=0.03,
        epochs=1.0,
        max_steps=0,
        save_steps=100,
        eval_steps=100,
        seed=42,
        hub_repo=None,
    )
    return argparse.Namespace(**{**base, **kw})


def test_training_arguments_for_a_gpu_run_use_fp16_checkpointing_and_no_hub():
    k = training_arguments(args(), Path("runs/x"), has_eval=True, cuda=True)
    assert k["fp16"] is True and k["use_cpu"] is False and k["gradient_checkpointing"] is True
    assert k["max_steps"] == -1 and k["eval_strategy"] == "steps" and k["warmup_steps"] == 0.03
    assert k["remove_unused_columns"] is False and k["label_names"] == ["labels"] and "push_to_hub" not in k


def test_hub_checkpointing_is_private_and_only_on_when_a_repo_is_given():
    k = training_arguments(args(hub_repo="me/x"), Path("runs/x"), has_eval=False, cuda=True)
    assert k["push_to_hub"] and k["hub_strategy"] == "checkpoint" and k["hub_private_repo"] is True
    assert k["eval_strategy"] == "no"


def test_cpu_runs_never_ask_for_fp16_and_a_step_limit_is_passed_through():
    k = training_arguments(args(max_steps=30), Path("runs/x"), has_eval=False, cuda=False)
    assert k["fp16"] is False and k["use_cpu"] is True and k["max_steps"] == 30
