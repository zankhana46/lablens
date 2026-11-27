"""Run Qwen2.5-VL over a dataset and write predictions for eval/score.py.

    uv run --group model python eval/infer.py --dataset data/datasets/dose_response/test.jsonl \
        --run-name base_task_b

Writes results/<run-name>/predictions.jsonl (one JSON per item, appended as it goes) and run_meta.json.
Rerunning the same command RESUMES: finished ids are skipped (Kaggle sessions can die mid-run).

Everything that affects the numbers is fixed here and recorded in run_meta.json: the prompt is the
dataset's own `question`, pixel limits are the same for every model, decoding is true greedy with no
repetition penalty (the model repo ships do_sample=true and repetition_penalty=1.05, which we override).
torch / transformers are imported only when a model is actually loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"  # frozen: results must name one exact model
PIXELS_PER_TOKEN = 28 * 28  # one visual token per 28x28 pixel block
MIN_TOKENS, MAX_TOKENS = 64, 1024  # same limits for baseline, fine-tuned model and CI
MAX_NEW_TOKENS = 256
BATCH_SIZE = 8
DEGENERATE_MIN_LEN = 8
DECODING = {"do_sample": False, "repetition_penalty": 1.0, "max_new_tokens": MAX_NEW_TOKENS}
DEFAULT_OUT = Path("results")


@dataclass(frozen=True)
class Generation:
    output: str
    new_tokens: int
    truncated: bool  # hit the token limit without finishing


# ------------------------------------------------------------------ pure helpers (no GPU, tested)


def build_messages(image_path: Path, question: str) -> list[dict]:
    """One user turn: the image, then the dataset's question verbatim (no system prompt)."""
    return [
        {
            "role": "user",
            "content": [{"type": "image", "path": str(image_path)}, {"type": "text", "text": question}],
        }
    ]


def is_degenerate(text: str) -> bool:
    """A long output made of one or two distinct characters, e.g. '!!!!!!!!': the signature of a numerical failure."""
    s = text.strip()
    return len(s) >= DEGENERATE_MIN_LEN and len(set(s)) <= 2


def chunked(items: Sequence, size: int) -> Iterator[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_existing(path: Path) -> list[dict]:
    """Valid prediction rows already on disk. A line cut off by a killed run is dropped and the file is
    rewritten cleanly, so appending can never leave a corrupt line in the middle."""
    if not path.exists():
        return []
    rows, bad = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.replace(tmp, path)
    return rows


def run(
    records: Sequence[dict],
    out_path: Path,
    generate: Callable[[Sequence[dict]], list[Generation]],
    batch_size: int,
    log: Callable[[str], None] = print,
) -> int:
    """Generate for every record not already in out_path; return how many were newly generated."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in load_existing(out_path)}
    todo = [r for r in records if r["id"] not in done]
    if done:
        log(f"resuming: {len(done)} done, {len(todo)} to go")
    started = time.time()
    with out_path.open("a") as f:
        for n, batch in enumerate(chunked(todo, batch_size), 1):
            gens = generate(batch)
            if len(gens) != len(batch):
                raise RuntimeError(f"generate returned {len(gens)} outputs for {len(batch)} items")
            for rec, g in zip(batch, gens, strict=True):
                row = {"id": rec["id"], "output": g.output, "new_tokens": g.new_tokens, "truncated": g.truncated}
                f.write(json.dumps(row) + "\n")
            f.flush()
            finished = min(n * batch_size, len(todo))
            log(f"  {finished}/{len(todo)}  ({(time.time() - started) / finished:.2f} s/item)")
    return len(todo)


def summarize(path: Path) -> dict:
    """Health counts over the whole predictions file."""
    rows = load_existing(path)
    return {
        "n": len(rows),
        "empty": sum(not r["output"].strip() for r in rows),
        "truncated": sum(bool(r.get("truncated")) for r in rows),
        "degenerate": sum(is_degenerate(r["output"]) for r in rows),
        "mean_new_tokens": round(sum(r.get("new_tokens", 0) for r in rows) / len(rows), 2) if rows else None,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ model layer (needs torch + transformers)


def load_model(model_id: str, revision: str | None, dtype_name: str, device: str, adapter: str | None = None):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    # `size` is the non-deprecated way to set the pixel limits (min_pixels/max_pixels is slated for removal).
    size = {"shortest_edge": MIN_TOKENS * PIXELS_PER_TOKEN, "longest_edge": MAX_TOKENS * PIXELS_PER_TOKEN}
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, size=size)
    processor.tokenizer.padding_side = "left"  # generation continues from the right edge, so pad on the left
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=dtype, attn_implementation="sdpa"
    )
    if adapter:  # a LoRA adapter on the unquantized base, left unmerged (as a LoRA-enabled server would run it)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.to(device).eval(), processor


def make_generator(model, processor, data_root: Path, device: str) -> Callable[[Sequence[dict]], list[Generation]]:
    import torch

    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])

    def generate(batch: Sequence[dict]) -> list[Generation]:
        messages = [build_messages(data_root / r["image_path"], r["question"]) for r in batch]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, **DECODING)
        new = ids[:, inputs["input_ids"].shape[1] :]
        texts = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        out = []
        for text, row in zip(texts, new.tolist(), strict=True):
            stop = next((i for i, t in enumerate(row) if t in eos_ids), None)
            out.append(
                Generation(text, len(row) if stop is None else stop + 1, stop is None and len(row) >= MAX_NEW_TOKENS)
            )
        return out

    return generate


def adapter_meta(adapter: str | None) -> dict | None:
    """What identifies the adapter a run used: its path or Hub id, and the weights' hash when it is a local folder."""
    if not adapter:
        return None
    weights = Path(adapter) / "adapter_model.safetensors"
    return {"path": adapter, "sha256": sha256_file(weights) if weights.exists() else None}


def versions(with_peft: bool = False) -> dict:
    import torch
    import transformers

    out = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__}
    if with_peft:
        import peft

        out["peft"] = peft.__version__
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--data-root", type=Path, default=Path("data"), help="folder the dataset's image_path is relative to"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION, help="'none' for a local model folder")
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder (or Hub repo) to apply on the base model")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None, help="only the first N items (smoke tests)")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    revision = None if args.revision == "none" else args.revision
    records = read_jsonl(args.dataset)[: args.limit]
    out_dir = args.out_dir / args.run_name
    out_path = out_dir / "predictions.jsonl"

    started = time.time()
    model, processor = load_model(args.model_id, revision, args.dtype, device, args.adapter)
    generate = make_generator(model, processor, args.data_root, device)
    run(records, out_path, generate, args.batch_size)

    meta = {
        "run_name": args.run_name,
        "model_id": args.model_id,
        "model_revision": revision,
        "adapter": adapter_meta(args.adapter),
        "dtype": args.dtype,
        "device": device,
        "attention": "sdpa",
        "batch_size": args.batch_size,
        "pixel_limits_tokens": {"min": MIN_TOKENS, "max": MAX_TOKENS},
        "decoding": DECODING,
        "prompt": "dataset `question` field, verbatim, no system prompt",
        "dataset": {
            "path": args.dataset.as_posix(),
            "sha256": sha256_file(args.dataset),
            "items_requested": len(records),
        },
        "versions": versions(with_peft=bool(args.adapter)),
        "health": summarize(out_path),
        "seconds_this_session": round(time.time() - started, 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["health"]))
    print(f"wrote {out_path} and run_meta.json")


if __name__ == "__main__":
    main()
