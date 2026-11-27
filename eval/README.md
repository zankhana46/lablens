# Evaluation

How a model gets scored: **infer** (GPU, on Kaggle) writes a predictions file, **score** (anywhere) turns it into
`results/<run>/metrics.json`. Metric definitions and the reasons for them are in the docstrings of
`metrics.py`, `parsing.py`, `stats.py` and `report.py`.

| File | Job |
|---|---|
| `schemas.py`, `parsing.py` | the Task B answer schemas; strict and lenient parsing of raw model text |
| `metrics.py` | score one output against one gold answer |
| `stats.py` | Wilson, bootstrap and paired confidence intervals |
| `report.py`, `score.py` | aggregate into `metrics.json` (strict + lenient, slices); the command-line scorer |
| `infer.py` | run Qwen2.5-VL over a dataset and write predictions (resumable) |
| `label_sheet.py` | build the blind HTML sheet for hand-labeling free-text answers (judge calibration) |
| `judge.py` | rubric judge: Yes/No probability for one fact of one free-text answer (Kaggle, small free text model) |
| `calibrate.py` | judge vs human labels: agreement, kappa, per fact type, disagreements |
| `gate.py` | regression gate: freeze a baseline, check a new run against it, verify baselines in CI |
| `pack_eval.py` | zip the test sets and their images for upload to Kaggle |

## Regression gate

`gate.py` stops a change (new prompt, retrained adapter, different decoding) from quietly making the model worse.
Reference runs are frozen as small files in `results/baselines/` (item ids, dataset hash, per-item values of the
gated metrics; no raw model outputs, so they are safe to commit). Gated metrics: Task A strict validity, exact match
and Tanimoto; Task B strict and lenient correctness.

```
make gate RUN=results/new_run BASELINE=results/baselines/base_task_b.json   # after scoring a new run
uv run python eval/gate.py freeze --run results/<run> --name <name>         # accept a run as the new reference
make gate-verify                                                            # part of `make check`, so part of CI
```

`check` compares the same items under both runs with a paired bootstrap and **fails only if a metric is
significantly worse** (the whole 95% interval of the change is below zero; `--tolerance` allows small drops).
Greedy decoding is deterministic, so an unchanged model differs by exactly zero and a failure means something real
changed. It refuses to compare runs of different datasets or item sets. `gate-verify` runs in CI (which has no GPU)
and fails if a baseline no longer matches its golden dataset file, so the test sets cannot change silently.
Limits: the model itself is not run in CI; several metrics are tested at once, so a borderline failure deserves a
look rather than automatic trust; the free-text judged score is not gated yet.

## Free-text judge and its calibration

`judge.py` (Phi-3.5-mini-instruct, text only, fixed revision) decides whether each rubric fact is met. Most
facts are a Yes/No next-word probability. Numeric facts (potency ratio, top plateau) are different: the model only
*reads* the number the answer states and code compares it with the exact bounds, because in the first version the
model said Yes to every ratio regardless of the accepted range.

Calibrated against 77 hand-labeled facts (40 items, `results/labels.json`; corrections to the labels are logged
inside it). Numbers come from `results/calibration/agreement_v1.json` and `agreement_v2.json`:

| Judge | Agreement with human (95% interval) | Cohen's kappa (95% interval) |
|---|---|---|
| v1: Yes/No for every fact | 85.7% [76.2, 91.8] | 0.71 [0.56, 0.86] |
| v2: numeric facts read then checked in code | 94.8% [87.4, 98.0] | 0.90 [0.79, 0.97] |

Caveats, all real:
- v2 was designed after seeing v1's errors on these same 77 labels, so its agreement is optimistic. A fresh blind
  holdout (answers from several models, shuffled) is the unbiased check and is still to be done.
- Each fact type has only 5-8 labeled facts, so per-type agreement is a rough indication, not a measurement.
- Known weakness: on the completeness *verdict* the judge answers No to answers that correctly say "incomplete"
  (5 of 40 items, always in that direction), so incomplete-curve verdicts are slightly under-credited. Planned
  fix: have the judge read complete / incomplete / unclear and let code compare, then re-measure.
- Judge-scored numbers must always be reported next to this calibration.

## Fixed settings (identical for every model, recorded in each `run_meta.json`)

- Prompt: the dataset's own `question`, verbatim, no system prompt.
- Image limits: 64 to 1,024 visual tokens (28x28 px each). Larger real patent images are downscaled.
- Decoding: greedy, `repetition_penalty=1.0`, at most 256 new tokens. (The model repo ships `do_sample=true`
  and `repetition_penalty=1.05`; `infer.py` overrides both.)
- Base model: `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`.

## Running on Kaggle

1. Locally: `make pack-eval`, then upload `build/eval_pack.zip` as a **private** Kaggle dataset (it contains
   third-party patent images; do not make it public). Also upload `eval/infer.py` (it needs only the standard
   library plus torch and transformers).
2. New notebook: accelerator GPU (T4), internet on (the model downloads from Hugging Face, about 7.5 GB).
   Install the pinned library: `pip install -q transformers==5.24.1 accelerate==1.16.0` (torchvision is required by
   the processor; Kaggle ships one, but check that it matches the installed torch).
3. **Smoke test first**: run 24 items twice, once with `--dtype fp16` and once with `--dtype fp32`, under different
   `--run-name`s. fp16 is a known risk for this model family. Compare the two predictions files. They should be mostly identical, with no empty or
   degenerate outputs (`run_meta.json` counts those). If fp16 misbehaves, use `--dtype fp32` or smaller batches.
4. Time it: the smoke run prints seconds per item. Estimate the full run (3,345 test items across the four sets, including the 200 free-text questions)
   before starting; anything over about an hour needs a decision first.
5. Full runs, one command per test set, for example:

   ```
   python infer.py --dataset /kaggle/input/lablens-eval-pack/data/datasets/dose_response/test.jsonl \
       --data-root /kaggle/input/lablens-eval-pack/data --run-name base_task_b --out-dir /kaggle/working/results
   ```

   Rerunning the same command resumes after a session dies.
6. Download `results/<run>/predictions.jsonl` and `run_meta.json`, place them under `results/<run>/` locally, then:

   ```
   uv run python eval/score.py --dataset data/datasets/dose_response/test.jsonl \
       --predictions results/base_task_b/predictions.jsonl --run-name base_task_b
   ```

The free-text set (`data/datasets/free_text/test.jsonl`) runs through the same `infer.py` command (run name
`base_free_text`). It is scored by the rubric judge, not by `score.py` (see `data/build_free_text.py`).

Always check `run_meta.json` first: `empty`, `truncated` and `degenerate` counts tell you whether the run is
trustworthy before you read any accuracy.
