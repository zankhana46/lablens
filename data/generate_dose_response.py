"""Generate the Task B dataset: dose-response plot + question -> JSON answer.

Each plot is rendered once and carries 2 questions (same image, different records).
Splits are made by plot id; every plot is generated independently from its own
seed, so there is no scaffold-style leakage to guard against.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from dose_response_render import render
from dose_response_spec import CompoundSpec, PlotSpec, sample_spec
from dose_response_truth import answer_complete, answer_ic50, answer_max_inhibition, answer_most_potent, most_potent
from rdkit_render import save_image

TASK = "dose_response_qa"
SEED = 42
QUESTIONS_PER_PLOT = 2
TYPE_WEIGHTS = {"ic50": 0.4, "max_inhibition": 0.2, "complete": 0.2, "most_potent": 0.2}

_PREFIX = "Task: dose_response_qa. "
TEMPLATES = {
    "ic50": _PREFIX
    + "What is the IC50 of {name}? Answer with JSON only, like "
    + '{{"status":"ok","compound":"{name}","ic50":<number>,"unit":"<nM, uM or M>"}}. '
    + 'If the IC50 cannot be determined from the plot, use "status":"cannot_determine" with null for ic50 and unit.',
    "max_inhibition": _PREFIX
    + "What is the maximum inhibition (%) of {name} at the highest tested concentration? "
    + 'Answer with JSON only, like {{"status":"ok","compound":"{name}","max_inhibition":<number>}}.',
    "complete": _PREFIX
    + "Is the dose-response curve of {name} complete, with both the bottom and top plateaus reached? "
    + 'Answer with JSON only, like {{"status":"ok","compound":"{name}","complete":<true or false>}}.',
    "most_potent": _PREFIX
    + "Which compound is the most potent (lowest IC50)? "
    + 'Answer with JSON only, like {{"status":"ok","most_potent":"<compound name>"}}.',
}

DATA_ROOT = Path("data")
IMAGE_DIR = DATA_ROOT / "images" / "dose_response"
DATASET_DIR = DATA_ROOT / "datasets" / "dose_response"
GENERATOR_FILES = [
    "dose_response_spec.py",
    "dose_response_truth.py",
    "dose_response_render.py",
    "generate_dose_response.py",
]


def pick_questions(spec: PlotSpec, seed: int) -> list[tuple[str, CompoundSpec | None]]:
    """Choose this plot's questions: type weights hold regardless of how many compounds there are."""
    rng = random.Random(f"{seed}:questions:{spec.plot_id}")
    candidates: list[tuple[str, CompoundSpec | None, float]] = []
    per_compound = [t for t in TYPE_WEIGHTS if t != "most_potent"]
    for qtype in per_compound:
        for c in spec.compounds:
            candidates.append((qtype, c, TYPE_WEIGHTS[qtype] / len(spec.compounds)))
    if most_potent(spec) is not None:
        candidates.append(("most_potent", None, TYPE_WEIGHTS["most_potent"]))
    chosen = []
    for _ in range(QUESTIONS_PER_PLOT):
        weights = [w for _, _, w in candidates]
        qtype, comp, _ = rng.choices(candidates, weights)[0]
        chosen.append((qtype, comp))
        candidates = [x for x in candidates if x[:2] != (qtype, comp)]
    return chosen


def question_text(qtype: str, compound: CompoundSpec | None) -> str:
    return TEMPLATES[qtype].format(name=compound.name if compound else "")


def truth_for(spec: PlotSpec, qtype: str, compound: CompoundSpec | None) -> dict:
    if qtype == "ic50":
        return answer_ic50(spec, compound)
    if qtype == "max_inhibition":
        return answer_max_inhibition(spec, compound)
    if qtype == "complete":
        return answer_complete(spec, compound)
    answer = answer_most_potent(spec)
    assert answer is not None, "most_potent was picked for an ambiguous plot"
    return answer


def make_plot_examples(
    plot_id: str, split: str, seed: int, image_dir: Path, data_root: Path, rank: int | None
) -> list[dict]:
    """Render one plot and return its question records."""
    spec = sample_spec(seed, plot_id)
    path = save_image(render(spec), image_dir / split / plot_id, spec.jpeg_quality)
    records = []
    for j, (qtype, compound) in enumerate(pick_questions(spec, seed)):
        truth = truth_for(spec, qtype, compound)
        records.append(
            {
                "id": f"dr_{plot_id}_q{j}",
                "task": TASK,
                "image_path": path.relative_to(data_root).as_posix(),
                "question": question_text(qtype, compound),
                "answer": json.dumps(truth, separators=(",", ":")),
                "metadata": {
                    "plot_id": plot_id,
                    "split": split,
                    "train_rank": rank,
                    "question_type": qtype,
                    "compound": compound.name if compound else None,
                    "truth": truth,
                    "answerable": truth["status"] == "ok",
                    "hard": spec.hard,
                    "n_compounds": len(spec.compounds),
                    "spec": spec.to_dict(),
                },
            }
        )
    return records


def build(sizes: dict[str, int], seed: int, image_dir: Path, data_root: Path, workers: int) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for split, n in sizes.items():
        jobs = [(f"{split}_{i:05d}", i if split == "train" else None) for i in range(n)]
        work = partial(_work, split=split, seed=seed, image_dir=image_dir, data_root=data_root)
        if workers == 1:
            groups = [work(j) for j in jobs]
        else:
            with Pool(workers) as pool:
                groups = pool.map(work, jobs, chunksize=50)
        out[split] = [r for g in groups for r in g]
        print(f"{split}: {n} plots, {len(out[split])} examples")
    return out


def _work(job: tuple[str, int | None], split: str, seed: int, image_dir: Path, data_root: Path) -> list[dict]:
    plot_id, rank = job
    return make_plot_examples(plot_id, split, seed, image_dir, data_root, rank)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(records: dict[str, list[dict]], dataset_dir: Path, data_root: Path, seed: int) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    manifest: dict = {
        "task": TASK,
        "seed": seed,
        "generator_sha256": {f: sha256_file(here / f) for f in GENERATOR_FILES},
        "splits": {},
    }
    for split, recs in records.items():
        path = dataset_dir / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in recs))
        image_hashes = hashlib.sha256()
        for image in sorted({r["image_path"] for r in recs}):
            image_hashes.update(sha256_file(data_root / image).encode())
        manifest["splits"][split] = {
            "n_examples": len(recs),
            "n_plots": len({r["metadata"]["plot_id"] for r in recs}),
            "jsonl_sha256": sha256_file(path),
            "images_sha256": image_hashes.hexdigest(),  # may differ across matplotlib / Pillow versions
        }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {dataset_dir}/ (train/val/test .jsonl + manifest.json)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-train-plots", type=int, default=8_000)
    parser.add_argument("--n-val-plots", type=int, default=250)
    parser.add_argument("--n-test-plots", type=int, default=600)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=DATA_ROOT, help="root for images/ and datasets/")
    args = parser.parse_args()

    sizes = {"train": args.n_train_plots, "val": args.n_val_plots, "test": args.n_test_plots}
    records = build(sizes, SEED, args.out / "images" / "dose_response", args.out, args.workers)
    write_dataset(records, args.out / "datasets" / "dose_response", args.out, SEED)


if __name__ == "__main__":
    main()
