"""QLoRA fine-tune of Qwen2.5-VL-3B-Instruct on ONE task (one adapter per task).

    # timing test: 30 optimizer steps, no hub, no eval
    python train_qlora.py --task dose_response --run-name timing_b --max-examples 480 --max-steps 30 --eval-n 0

    # a real run (resumes automatically if a checkpoint exists locally or on the Hub)
    python train_qlora.py --task ocsr --run-name qlora_a_v1 --max-examples 4000 --hub-repo YOU/lablens-a-v1

Design choices, each with its reason:
  * Base weights of the LANGUAGE model are frozen in 4-bit NF4 (fits a 16 GB T4). The VISION tower stays fp16 and is
    not trained, so inference with a plain fp16 base sees exactly the features training saw.
  * LoRA (rank 16) on the language model's attention and MLP projections only. The regex is anchored to
    `model.language_model.layers` because the vision tower has identically named gate/up/down_proj layers.
    Language-side LoRA is also what vLLM can hot-swap at serving time.
  * T4 has no bf16: fp16 autocast with a gradient scaler; LoRA weights are fp32 (peft's default).
  * Loss only on the answer tokens (+ the closing <|im_end|>); the image and prompt are masked out.
  * The prompt is the dataset's own `question`, verbatim, and image pixel limits equal eval/infer.py's, so training
    and evaluation see the same inputs.
  * Training subsets are nested prefixes (first N by train_rank), so data-scaling runs are comparable.
torch / transformers / peft are imported only when a model is built.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "eval"):  # flat layout on Kaggle, repo layout locally
    sys.path.insert(0, str(folder))
from infer import MAX_TOKENS, MIN_TOKENS, MODEL_ID, MODEL_REVISION, PIXELS_PER_TOKEN  # noqa: E402

TASK_DIRS = {"ocsr": "datasets/ocsr", "dose_response": "datasets/dose_response"}
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LORA_TARGET_REGEX = r"^model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
BNB_SKIP_MODULES = ["visual", "lm_head"]  # keep the vision tower and output head unquantized
ASSISTANT_MARKER = "<|im_start|>assistant\n"
END_TOKEN = "<|im_end|>"
IGNORE = -100
DEFAULTS = {
    "learning_rate": 2e-4,
    "batch_size": 2,
    "grad_accum": 8,
    "epochs": 1.0,
    "warmup": 0.03,  # fraction of total steps (transformers 5 reads a float below 1 as a ratio)
    "save_steps": 100,
    "eval_steps": 100,
    "eval_n": 200,
    "seed": 42,
}


# ------------------------------------------------------------------ pure helpers (tested, no GPU)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_examples(records: Sequence[dict], n: int | None) -> list[dict]:
    """The first n records by train_rank (then id). Subsets are nested: the first 1,000 are inside the first 2,000."""
    ordered = sorted(records, key=lambda r: (r["metadata"].get("train_rank", 0), r["id"]))
    if n is None:
        return ordered
    if n > len(ordered):
        raise ValueError(f"asked for {n} examples but only {len(ordered)} exist")
    return ordered[:n]


def build_messages(image_path: Path, question: str, answer: str | None = None) -> list[dict]:
    """The same user turn as inference; with an answer, the assistant turn is appended for training."""
    messages = [
        {"role": "user", "content": [{"type": "image", "path": str(image_path)}, {"type": "text", "text": question}]}
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return messages


def find_last(sequence: Sequence[int], pattern: Sequence[int]) -> int | None:
    """Start index of the last occurrence of `pattern` in `sequence`, or None."""
    m = len(pattern)
    for start in range(len(sequence) - m, -1, -1):
        if list(sequence[start : start + m]) == list(pattern):
            return start
    return None


def make_labels(
    input_ids: Sequence[int], attention_mask: Sequence[int], marker: Sequence[int], end_id: int
) -> list[int]:
    """Labels for one right-padded row: only the assistant's answer and its closing <|im_end|> are trained on.

    The prompt (system text, image tokens, question), the padding, and the template's trailing newline are IGNORE."""
    length = sum(attention_mask)
    ids = list(input_ids[:length])
    marker_at = find_last(ids, marker)
    if marker_at is None:
        raise ValueError("assistant marker not found in the sequence; cannot tell where the answer starts")
    start = marker_at + len(marker)
    end = find_last(ids, [end_id])
    if end is None or end < start:
        raise ValueError("no closing end-of-turn token after the answer")
    labels = [IGNORE] * len(input_ids)
    labels[start : end + 1] = ids[start : end + 1]
    return labels


def optimizer_steps(n_examples: int, batch_size: int, grad_accum: int, epochs: float) -> int:
    """Number of optimizer updates for the run (what the scheduler sees as total steps)."""
    return max(1, math.ceil(math.ceil(n_examples * epochs / batch_size) / grad_accum))


def training_arguments(args: argparse.Namespace, output_dir: Path, has_eval: bool, cuda: bool) -> dict:
    """Keyword arguments for transformers.TrainingArguments (kept pure so it can be tested)."""
    kwargs = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_steps": args.warmup,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps if args.max_steps else -1,
        "fp16": cuda,
        "use_cpu": not cuda,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 2,
        "eval_strategy": "steps" if has_eval else "no",
        "eval_steps": args.eval_steps,
        "report_to": "none",
        "remove_unused_columns": False,  # the collator reads our own record fields
        "label_names": ["labels"],
        "dataloader_num_workers": 2 if cuda else 0,
        "seed": args.seed,
        "data_seed": args.seed,
    }
    if args.hub_repo:
        kwargs.update(
            {"push_to_hub": True, "hub_model_id": args.hub_repo, "hub_strategy": "checkpoint", "hub_private_repo": True}
        )
    return kwargs


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------------ model layer (needs torch, transformers, peft)


def load_processor(model_id: str, revision: str | None):
    from transformers import AutoProcessor

    size = {"shortest_edge": MIN_TOKENS * PIXELS_PER_TOKEN, "longest_edge": MAX_TOKENS * PIXELS_PER_TOKEN}
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, size=size)  # same limits as infer.py
    processor.tokenizer.padding_side = "right"  # training pads on the right; inference pads on the left
    return processor


def load_model(model_id: str, revision: str | None, quantize: bool, dtype_name: str, device: str):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    dtype = {"fp16": torch.float16, "fp32": torch.float32}[dtype_name]
    kwargs: dict = {"revision": revision, "dtype": dtype, "attn_implementation": "sdpa"}
    if quantize:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=BNB_SKIP_MODULES,
        )
        kwargs["device_map"] = {"": torch.device(device).index or 0}
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    if not quantize:
        model = model.to(device)
    model.config.use_cache = False
    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_REGEX,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora)


class Collator:
    """Turns records into a padded batch with answer-only labels."""

    def __init__(self, processor, data_root: Path):
        tok = processor.tokenizer
        self.processor = processor
        self.data_root = data_root
        self.marker = tok.encode(ASSISTANT_MARKER, add_special_tokens=False)
        self.end_id = tok.convert_tokens_to_ids(END_TOKEN)

    def __call__(self, records: Sequence[dict]) -> dict:
        import torch

        messages = [build_messages(self.data_root / r["image_path"], r["question"], r["answer"]) for r in records]
        batch = self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs={"padding": True}
        )
        rows = zip(batch["input_ids"].tolist(), batch["attention_mask"].tolist(), strict=True)
        batch["labels"] = torch.tensor([make_labels(i, m, self.marker, self.end_id) for i, m in rows])
        return batch


def restore_from_hub(repo: str, output_dir: Path) -> None:
    """Download the last checkpoint of an earlier session, if the repo has one."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        snapshot_download(repo_id=repo, allow_patterns=["last-checkpoint/*"], local_dir=output_dir)
    except RepositoryNotFoundError:
        pass  # first session: nothing to restore


def versions() -> dict:
    import peft
    import torch
    import transformers

    out = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__}
    out["peft"] = peft.__version__
    try:
        import bitsandbytes

        out["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        out["bitsandbytes"] = None
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=sorted(TASK_DIRS), required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"), help="folder holding datasets/ and images/")
    p.add_argument("--out-dir", type=Path, default=Path("runs"))
    p.add_argument("--max-examples", type=int, default=None, help="first N training records by train_rank")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (timing tests)")
    p.add_argument("--hub-repo", default=None, help="private Hugging Face repo for checkpoints; needs HF_TOKEN")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--revision", default=MODEL_REVISION, help="'none' for a local model folder")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--no-quant", action="store_true", help="skip 4-bit (CPU dry runs on a tiny model)")
    p.add_argument("--learning-rate", type=float, default=DEFAULTS["learning_rate"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--grad-accum", type=int, default=DEFAULTS["grad_accum"])
    p.add_argument("--epochs", type=float, default=DEFAULTS["epochs"])
    p.add_argument("--warmup", type=float, default=DEFAULTS["warmup"])
    p.add_argument("--save-steps", type=int, default=DEFAULTS["save_steps"])
    p.add_argument("--eval-steps", type=int, default=DEFAULTS["eval_steps"])
    p.add_argument(
        "--eval-n", type=int, default=DEFAULTS["eval_n"], help="validation records for the loss curve; 0 = off"
    )
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    args = p.parse_args(argv)

    import torch
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    class Records(Dataset):
        def __init__(self, rows: list[dict]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> dict:
            return self.rows[i]

    set_seed(args.seed)
    folder = args.data_root / TASK_DIRS[args.task]
    train_rows = select_examples(read_jsonl(folder / "train.jsonl"), args.max_examples)
    val_rows = select_examples(read_jsonl(folder / "val.jsonl"), args.eval_n) if args.eval_n else []
    revision = None if args.revision == "none" else args.revision
    output_dir = args.out_dir / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.hub_repo:
        restore_from_hub(args.hub_repo, output_dir)

    processor = load_processor(args.model_id, revision)
    model = load_model(args.model_id, revision, not args.no_quant, args.dtype, args.device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"train examples {len(train_rows)}, val {len(val_rows)}, trainable parameters {trainable / 1e6:.1f}M")
    steps = args.max_steps or optimizer_steps(len(train_rows), args.batch_size, args.grad_accum, args.epochs)
    print(f"optimizer steps this run: {steps} (effective batch {args.batch_size * args.grad_accum})")

    cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    arguments = TrainingArguments(**training_arguments(args, output_dir, bool(val_rows), cuda))
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=Records(train_rows),
        eval_dataset=Records(val_rows) if val_rows else None,
        data_collator=Collator(processor, args.data_root),
    )
    resume = get_last_checkpoint(str(output_dir)) if output_dir.exists() else None
    if resume:
        print(f"resuming from {resume}")
    started = time.time()
    result = trainer.train(resume_from_checkpoint=resume)
    seconds = time.time() - started

    trainer.save_model(str(output_dir / "adapter"))
    if args.hub_repo:
        trainer.push_to_hub()
    n_seen = result.metrics.get("train_samples_per_second")
    meta = {
        "run_name": args.run_name,
        "task": args.task,
        "base_model": args.model_id,
        "base_revision": revision,
        "dtype": args.dtype,
        "quantized_4bit": not args.no_quant,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "target_regex": LORA_TARGET_REGEX},
        "hyperparameters": {
            k: getattr(args, k) for k in ("learning_rate", "batch_size", "grad_accum", "epochs", "warmup", "seed")
        },
        "train_examples": len(train_rows),
        "optimizer_steps": steps,
        "trainable_parameters": trainable,
        "datasets": {
            "train_sha256": sha256_file(folder / "train.jsonl"),
            "val_sha256": sha256_file(folder / "val.jsonl"),
        },
        "result": {k: result.metrics.get(k) for k in ("train_loss", "train_runtime", "train_samples_per_second")},
        "seconds_this_session": round(seconds, 1),
        "seconds_per_example": round(1 / n_seen, 3) if n_seen else None,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
        "versions": versions(),
        "env": {"hf_token_present": bool(os.environ.get("HF_TOKEN"))},
    }
    (output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    (output_dir / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("train_examples", "optimizer_steps", "result", "seconds_per_example", "peak_gpu_memory_gb")
            }
        )
    )


if __name__ == "__main__":
    main()
