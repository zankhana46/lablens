"""Rubric judge for free-text answers: for each (answer, fact) pair, is the fact met?

    uv run --group model python eval/judge.py --dataset data/datasets/free_text/test.jsonl \
        --predictions results/base_free_text/predictions.jsonl --run-name judge_base_free_text

A small text-only model (never the model under test, never shown the image) sees the question, the answer,
and ONE fact with its true value. Two modes:
  * most facts: it is not asked to write anything; we compare how likely its next word is "Yes" versus "No".
    That always yields a verdict (no parsing failures) and a confidence (`p_yes`).
  * numeric facts (potency ratio, top plateau): small models cannot reliably compare a number with a range (in
    calibration it said Yes to every ratio), so the model only READS the number the answer states and code
    checks it against the exact bounds. p_yes is then 1.0 or 0.0; `extracted` records what was read.
The judge is only trustworthy to the extent eval/calibrate.py measures against human labels.
torch / transformers are imported only when a model is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

JUDGE_MODEL_ID = "microsoft/Phi-3.5-mini-instruct"  # MIT licence; different family from the Qwen model under test
JUDGE_REVISION = "2fe192450127e6a83f7441aef6e3ca586c338b77"  # frozen: results must name one exact judge
BATCH_SIZE = 8
YES_WORDS = ("Yes", "▁Yes", " Yes", "YES")  # tokenizers differ on leading-space variants; pool them
NO_WORDS = ("No", "▁No", " No", "NO")
UNSURE_BAND = (0.2, 0.8)  # p_yes inside this band is a low-confidence verdict
MAX_EXTRACT_TOKENS = 12  # a number and nothing else

INSTRUCTIONS = """You grade one answer against one checklist fact about a dose-response plot.
You cannot see the plot. Use only the TRUE VALUE given.

Rules:
- Compare what the ANSWER says with the TRUE VALUE. Do not use your own knowledge.
- Reply Yes only if the answer clearly states the fact and it matches the true value.
- If an ACCEPTED RANGE is given, a number the answer states counts as Yes only if it lies inside the range
  (inclusive); outside the range is No. A value written as a power of ten, such as 10^-5, means exactly that
  value (0.00001) and is not rounded to the nearest accepted value.
- If the answer hedges between options, contradicts itself, or does not mention the fact, reply No.
- Judge only this one fact. Ignore other mistakes or good points in the answer.

Reply with exactly one word: Yes or No."""

EXTRACT_INSTRUCTIONS = """You read one number out of an answer about a dose-response plot.
Copy the number the ANSWER states for the QUANTITY asked. Do not calculate, convert, round or correct it.
Reply with only that number, for example 12.5 (no units, no words).
If the answer states no such number, or gives several conflicting numbers, reply NONE."""

NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------ pure helpers (tested, no GPU)


def build_messages(question: str, answer: str, fact: dict) -> list[dict]:
    lines = [
        f"QUESTION: {question}",
        f"ANSWER: {answer.strip()}",
        f"FACT TO CHECK: {fact['statement']}",
        f"TRUE VALUE: {fact['truth']}",
    ]
    if fact.get("accepted"):
        lines.append(f"ACCEPTED RANGE: {fact['accepted']}")
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": "\n".join(lines)}]


def build_extract_messages(answer: str, fact: dict) -> list[dict]:
    user = f"ANSWER: {answer.strip()}\nQUANTITY: {fact['quantity']}"
    return [{"role": "system", "content": EXTRACT_INSTRUCTIONS}, {"role": "user", "content": user}]


def parse_number(text: str) -> float | None:
    """The one number in the text, or None if there is none or more than one (a hedge counts as no answer)."""
    found = NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text))
    return float(found[0]) if len(found) == 1 else None


def in_bounds(value: float, bounds: Sequence[float]) -> bool:
    """Inclusive on both ends (with a hair of float slack), exactly as the human labelers were told."""
    low, high = bounds
    eps = 1e-9 * max(1.0, abs(high))
    return low - eps <= value <= high + eps


def prompt_sha256() -> str:
    return hashlib.sha256((INSTRUCTIONS + "\n---\n" + EXTRACT_INSTRUCTIONS).encode()).hexdigest()


def verdict_from_logits(yes: float, no: float) -> tuple[float, bool]:
    """(p_yes, verdict) from the log-probability-scale scores of 'Yes' and 'No' (stable for large gaps)."""
    gap = yes - no
    p_yes = 1.0 / (1.0 + math.exp(-gap)) if gap >= 0 else math.exp(gap) / (1.0 + math.exp(gap))
    return p_yes, p_yes > 0.5


def judge_tasks(records: Sequence[dict], outputs: dict[str, str], ids: set[str] | None = None) -> list[dict]:
    """One task per (item, fact) in dataset order. Errors out if an item has no model output."""
    tasks = []
    for r in records:
        if ids is not None and r["id"] not in ids:
            continue
        if r["id"] not in outputs:
            raise ValueError(f"no model output for {r['id']}")
        for f in r["metadata"]["facts"]:
            task = {"id": r["id"], "key": f["key"], "messages": build_messages(r["question"], outputs[r["id"]], f)}
            if f.get("bounds"):  # numeric fact: read the number, let code compare
                task["bounds"] = tuple(f["bounds"])
                task["extract_messages"] = build_extract_messages(outputs[r["id"]], f)
            tasks.append(task)
    return tasks


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ model layer (needs torch + transformers)


def load_judge(device: str, dtype_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(JUDGE_MODEL_ID, revision=JUDGE_REVISION)
    tokenizer.padding_side = "left"  # we read the last position, so pad on the left
    model = AutoModelForCausalLM.from_pretrained(JUDGE_MODEL_ID, revision=JUDGE_REVISION, dtype=dtype)
    return model.to(device).eval(), tokenizer


def word_ids(tokenizer, words: Sequence[str]) -> list[int]:
    """Token ids of the variants that are exactly ONE token. A variant that splits in two (for example ' Yes'
    becomes '\u2581' + '\u2581Yes') would contribute its shared first piece, which is not the word."""
    ids = set()
    for w in words:
        encoded = tokenizer.encode(w, add_special_tokens=False)
        if len(encoded) == 1:
            ids.add(encoded[0])
    if not ids:
        raise RuntimeError(f"none of {list(words)} is a single token for this tokenizer")
    return sorted(ids)


def score_yes_no(model, tokenizer, tasks: Sequence[dict], batch_size: int, device: str, log=print) -> list[dict]:
    import torch

    yes_ids, no_ids = word_ids(tokenizer, YES_WORDS), word_ids(tokenizer, NO_WORDS)
    if set(yes_ids) & set(no_ids):
        raise RuntimeError("Yes/No token ids overlap; the judge cannot separate the two answers")
    rows, started = [], time.time()
    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(t["messages"], add_generation_prompt=True, tokenize=False) for t in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            last = model(**inputs).logits[:, -1, :].float()
        logp = torch.log_softmax(last, dim=-1)
        yes = torch.logsumexp(logp[:, yes_ids], dim=-1).tolist()
        no = torch.logsumexp(logp[:, no_ids], dim=-1).tolist()
        for t, y, n in zip(batch, yes, no, strict=True):
            p_yes, verdict = verdict_from_logits(y, n)
            rows.append({"id": t["id"], "key": t["key"], "p_yes": round(p_yes, 6), "verdict": verdict})
        done = min(start + batch_size, len(tasks))
        log(f"  {done}/{len(tasks)}  ({(time.time() - started) / done:.2f} s/fact)")
    return rows


def score_numeric(model, tokenizer, tasks: Sequence[dict], batch_size: int, device: str, log=print) -> list[dict]:
    """Numeric facts: the model only reads the number; code checks it against the bounds."""
    import torch

    rows = []
    for start in range(0, len(tasks), batch_size):
        batch = tasks[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(t["extract_messages"], add_generation_prompt=True, tokenize=False)
            for t in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=MAX_EXTRACT_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id
            )
        raw = tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for t, text in zip(batch, raw, strict=True):
            value = parse_number(text)
            ok = value is not None and in_bounds(value, t["bounds"])
            rows.append(
                {
                    "id": t["id"],
                    "key": t["key"],
                    "p_yes": 1.0 if ok else 0.0,
                    "verdict": ok,
                    "extracted": value,
                    "raw": text.strip(),
                }
            )
        log(f"  numeric {min(start + batch_size, len(tasks))}/{len(tasks)}")
    return rows


def score_tasks(model, tokenizer, tasks: Sequence[dict], batch_size: int, device: str, log=print) -> list[dict]:
    """Verdicts for every task, in task order."""
    done: dict[tuple[str, str], dict] = {}
    for row in score_yes_no(model, tokenizer, [t for t in tasks if "bounds" not in t], batch_size, device, log):
        done[(row["id"], row["key"])] = row
    for row in score_numeric(model, tokenizer, [t for t in tasks if "bounds" in t], batch_size, device, log):
        done[(row["id"], row["key"])] = row
    return [done[(t["id"], t["key"])] for t in tasks]


def health(rows: Sequence[dict]) -> dict:
    lo, hi = UNSURE_BAND
    return {
        "n": len(rows),
        "yes_rate": round(sum(r["verdict"] for r in rows) / len(rows), 4) if rows else None,
        "low_confidence": sum(lo <= r["p_yes"] <= hi for r in rows),
        "numeric_facts": sum("extracted" in r for r in rows),
        "numeric_unread": sum("extracted" in r and r["extracted"] is None for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ids-file", type=Path, default=None, help="calibration_ids.json: judge only these items")
    parser.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None, help="only the first N facts (smoke tests)")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    records = read_jsonl(args.dataset)
    outputs = {r["id"]: r["output"] for r in read_jsonl(args.predictions)}
    ids = set(json.loads(args.ids_file.read_text())["ids"]) if args.ids_file else None
    tasks = judge_tasks(records, outputs, ids)[: args.limit]

    started = time.time()
    model, tokenizer = load_judge(device, args.dtype)
    rows = score_tasks(model, tokenizer, tasks, args.batch_size, device)

    out_dir = args.out_dir / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "judgments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    import transformers

    meta = {
        "run_name": args.run_name,
        "judge_model": JUDGE_MODEL_ID,
        "judge_revision": JUDGE_REVISION,
        "dtype": args.dtype,
        "method": "next-token probability of Yes vs No, no generation",
        "instructions_sha256": prompt_sha256(),
        "dataset": {"path": args.dataset.as_posix(), "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest()},
        "predictions_sha256": hashlib.sha256(args.predictions.read_bytes()).hexdigest(),
        "ids_file": args.ids_file.as_posix() if args.ids_file else None,
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "health": health(rows),
        "seconds_this_session": round(time.time() - started, 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["health"]))
    print(f"wrote {out_dir}/judgments.jsonl and run_meta.json")


if __name__ == "__main__":
    main()
