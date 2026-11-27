import json
from pathlib import Path

import pytest

from infer import (
    DECODING,
    MAX_TOKENS,
    MIN_TOKENS,
    Generation,
    adapter_meta,
    build_messages,
    chunked,
    is_degenerate,
    load_existing,
    run,
    summarize,
)

RECORDS = [{"id": f"r{i}", "image_path": f"images/{i}.png", "question": f"q{i}"} for i in range(5)]


def fake_generate(batch):
    return [Generation(f"answer-{r['id']}", 3, False) for r in batch]


def test_messages_have_the_image_then_the_verbatim_question():
    m = build_messages(Path("data/x.png"), "Task: x. What?")
    assert len(m) == 1 and m[0]["role"] == "user"
    content = m[0]["content"]
    assert content[0] == {"type": "image", "path": "data/x.png"}
    assert content[1] == {"type": "text", "text": "Task: x. What?"}


def test_decoding_is_true_greedy_without_repetition_penalty():
    # The model repo ships do_sample=true and repetition_penalty=1.05; we must override both explicitly.
    assert DECODING["do_sample"] is False and DECODING["repetition_penalty"] == 1.0


def test_pixel_limits_are_sane_and_cover_our_synthetic_images():
    assert MIN_TOKENS < 255 and MAX_TOKENS > 418  # largest synthetic image is ~418 visual tokens


def test_degenerate_detection():
    assert is_degenerate("!!!!!!!!!!") and is_degenerate("  ababababab ")
    assert not is_degenerate("CC(=O)Oc1ccccc1C(=O)O") and not is_degenerate("ok") and not is_degenerate("")


def test_chunked():
    assert [list(c) for c in chunked([1, 2, 3, 4, 5], 2)] == [[1, 2], [3, 4], [5]]


def test_run_writes_one_row_per_item(tmp_path):
    out = tmp_path / "preds.jsonl"
    assert run(RECORDS, out, fake_generate, batch_size=2, log=lambda _: None) == 5
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [f"r{i}" for i in range(5)]
    assert rows[0] == {"id": "r0", "output": "answer-r0", "new_tokens": 3, "truncated": False}


def test_rerun_resumes_and_never_regenerates_finished_items(tmp_path):
    out = tmp_path / "preds.jsonl"
    run(RECORDS[:3], out, fake_generate, 2, log=lambda _: None)
    seen = []

    def spy(batch):
        seen.extend(r["id"] for r in batch)
        return fake_generate(batch)

    assert run(RECORDS, out, spy, 2, log=lambda _: None) == 2
    assert seen == ["r3", "r4"]
    assert len(load_existing(out)) == 5


def test_a_line_cut_off_by_a_killed_run_is_repaired_before_appending(tmp_path):
    out = tmp_path / "preds.jsonl"
    run(RECORDS[:2], out, fake_generate, 2, log=lambda _: None)
    out.write_text(out.read_text() + '{"id": "r2", "outp')  # killed mid-write
    run(RECORDS, out, fake_generate, 2, log=lambda _: None)
    rows = [json.loads(line) for line in out.read_text().splitlines()]  # every line must parse
    assert [r["id"] for r in rows] == [f"r{i}" for i in range(5)]


def test_mismatched_batch_output_is_an_error(tmp_path):
    with pytest.raises(RuntimeError):
        run(RECORDS, tmp_path / "p.jsonl", lambda batch: [], 2, log=lambda _: None)


def test_summary_counts_failures(tmp_path):
    out = tmp_path / "preds.jsonl"
    rows = [
        {"id": "a", "output": "fine", "new_tokens": 4, "truncated": False},
        {"id": "b", "output": "  ", "new_tokens": 1, "truncated": False},
        {"id": "c", "output": "!!!!!!!!!!", "new_tokens": 256, "truncated": True},
    ]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = summarize(out)
    assert (s["n"], s["empty"], s["truncated"], s["degenerate"]) == (3, 1, 1, 1)
    assert s["mean_new_tokens"] == pytest.approx(87.0)


def test_predictions_file_is_readable_by_the_scorer(tmp_path):
    from score import load_outputs

    out = tmp_path / "preds.jsonl"
    run(RECORDS, out, fake_generate, 2, log=lambda _: None)
    kept, outputs = load_outputs(load_existing(out), RECORDS, allow_partial=False)
    assert len(kept) == 5 and outputs[0] == "answer-r0"


def test_adapter_meta_identifies_a_local_adapter_by_hash_and_a_hub_id_by_name(tmp_path):
    assert adapter_meta(None) is None
    folder = tmp_path / "adapter"
    folder.mkdir()
    (folder / "adapter_model.safetensors").write_bytes(b"weights")
    meta = adapter_meta(str(folder))
    assert meta["path"] == str(folder) and len(meta["sha256"]) == 64
    assert adapter_meta("someone/lablens-a") == {"path": "someone/lablens-a", "sha256": None}
