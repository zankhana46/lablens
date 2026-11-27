# LabLens

A small vision-language model for reading drug-discovery figures, fine-tuned on free compute.

[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) is fine-tuned with QLoRA on two tasks:

1. **Molecule image → SMILES.** Read a drawn chemical structure and return its SMILES string.
2. **Dose-response plot QA.** Answer questions about an assay plot (IC50, maximum inhibition,
   whether the curve is complete, which compound is most potent) with machine-checkable JSON,
   and say `cannot_determine` when the plot does not show the answer.

The model is served with vLLM, exposed through an MCP server (with tracing and output guardrails) and a small web page,
and measured with an evaluation harness (frozen golden sets, metrics, an LLM judge, a CI regression gate).

## Demo

![LabLens demo (sped up 3x): a molecule read, a dose-response plot analysed, a comparison, the About tab](docs/demo.gif)

The web page running live on a Kaggle T4 (sped up 3x). It reads a molecule drawing, answers four questions about a
dose-response plot, compares two molecules, and shows warnings when an answer is not usable. Full video: _link to be added_.

| Molecule to SMILES | Dose-response plot |
|---|---|
| ![A drawing read as a valid SMILES, with a redrawn picture to compare](docs/demo_molecule.png) | ![Four answers for one compound, each checked](docs/demo_dose_response.png) |
| **A failed read is reported, not hidden** | **Measured accuracy in the About tab** |
| ![The second drawing is not read as a valid structure, so no comparison is made](docs/demo_compare.png) | ![Model, adapters and test-set results with 95% intervals](docs/demo_about.png) |

"Valid" means RDKit can parse the answer, not that the molecule is the right one: exact match is 18.4% on synthetic
drawings and 6.2% on real patent drawings (see Results).

## Status

Work is organised in eight milestones. **Milestones 1-7 are done: the model is fine-tuned, measured against the untrained
baseline, served with vLLM, exposed through an MCP server, and traced and guarded (every tool call is traced to a local file
and carries warning flags). A small web page over the tools has run live in Kaggle. Only the final polish (milestone 8) is
left.** Every number here comes from `results/` or a dataset manifest.

| # | Milestone | State |
|---|---|---|
| 1 | Scaffold (tooling, CI, docs) | done |
| 2 | Data | done |
| 3 | Evaluation harness and baselines | done: scoring, base-model baselines, 200-item free-text set with a calibrated judge, regression gate (judge caveats in [eval/README.md](eval/README.md)) |
| 4 | Fine-tuning | done: two QLoRA adapters trained and evaluated on every test set (results below) |
| 5 | Serving (vLLM) | done: one server, both adapters, accuracy matches the Hugging Face evaluation (see Serving below, [serve/README.md](serve/README.md)) |
| 6 | MCP server | done: five tools ([mcp_server/README.md](mcp_server/README.md)), tested offline and run against the live served model on Kaggle |
| 7 | Observability and guardrails | done: local trace file and output flags ([mcp_server/README.md](mcp_server/README.md)); optional Langfuse export is built and tested offline but was not used |
| - | Web page (not one of the eight) | done: Gradio page over the tools, run live in Kaggle ([frontend/README.md](frontend/README.md)) |
| 8 | Polish | done except the first CI run after publishing |

## Results: untrained model, pilot, fine-tuned

`Qwen/Qwen2.5-VL-3B-Instruct` before and after QLoRA fine-tuning, all runs with the same fp16 base, greedy decoding,
prompts and image limits (settings in [eval/README.md](eval/README.md)). **Base** = no training. **Pilot** = adapter
trained on 1,000 examples. **Main** = adapter trained on 4,000 examples (one epoch, about 1.3-1.6 hours per adapter on
a free Kaggle T4). Brackets are 95% intervals; every value is computed from `results/*/metrics.json`.

**Task A, molecule image to SMILES** (strict scoring):

| Test set | Model | Valid SMILES | Exact match | Mean Tanimoto |
|---|---|---|---|---|
| synthetic drawings (`ocsr`, 1,000) | base | 36.2% (33.3-39.2) | 0.0% (0.0-0.4) | 0.054 (0.049-0.059) |
| | pilot | 75.0% (72.2-77.6) | 8.6% (7.0-10.5) | 0.402 (0.381-0.422) |
| | **main** | **79.5%** (76.9-81.9) | **18.4%** (16.1-20.9) | **0.508** (0.485-0.529) |
| real patent drawings (`ocsr_real`, 945) | base | 40.7% (37.7-43.9) | 0.1% (0.0-0.6) | 0.061 (0.055-0.066) |
| | **main** | **74.7%** (71.8-77.4) | **6.2%** (4.9-8.0) | **0.341** (0.322-0.359) |

**Task B, dose-response plot questions** (`dose_response`, 1,200 items). Strict = exactly the requested JSON;
lenient = answer recovered from surrounding prose or code fences:

| Model | Strict format compliance | Strict correct | Lenient correct |
|---|---|---|---|
| base | 39.5% (36.8-42.3) | 26.1% (23.7-28.6) | 50.7% (47.9-53.6) |
| pilot | 99.9% | 61.9% (59.1-64.6) | 61.9% (59.1-64.6) |
| **main** | **100%** | **78.4%** (76.0-80.7) | **78.4%** (76.0-80.7) |

The main adapter by question type (strict correct): most potent compound 99.2% (127 items), max inhibition 95.9% (294),
curve complete 89.2% (295), **IC50 55.8% (484)**.

**Free-text answers** (200 open questions, 380 rubric facts, scored by a text-only judge on the same items for both
models; intervals come from resampling whole items):

| Measure | Base | Main | Change |
|---|---|---|---|
| mean share of facts met | 51.0% | 72.4% | +21.4 points (+14.9 to +28.0) |
| all facts met | 25.5% | 49.0% | +23.5 points (+16.0 to +31.0) |

### What these numbers do and do not say

- Fine-tuning fixed the output format and raised accuracy on every task. The gain from 1,000 to 4,000 training
  examples was large on all of them (Task A exact match 8.6% to 18.4%, Task B 61.9% to 78.4%). Each size was trained
  once with one seed, so this shows that more data helped, not how fast accuracy grows with data.
- **Training used synthetic images only.** On real patent drawings exact match is 6.2%, about a third of the 18.4% on
  synthetic drawings. The synthetic figure should not be read as real-world performance.
- IC50 is the weak question type. Of the 484 IC50 items, 270 are right (237 correct values plus 33 correct
  "cannot determine"); the wrong values are mostly near-misses of a factor of 2 to 3 (the pass mark is within a factor
  of 2), and only about 5% are off by more than a factor of 10. The model slightly underestimates.
- The free-text judge was calibrated against human labels on base-model answers only (94.8% agreement, kappa 0.90,
  an optimistic estimate; see [eval/README.md](eval/README.md)). Fine-tuned answers are shorter and styled differently,
  so the free-text comparison is indicative, not firm. Per-fact-type detail is in `results/judged_free_text.json`
  (20-40 items per type).
- The adapters were trained on Task B's JSON questions, not on the free-text ones, yet free-text scores rose.
- A frontier-model comparison was skipped to keep the project free.

## Serving

One vLLM server holds the base model and both adapters and picks the adapter per request. It runs inside a free Kaggle
T4 session (no always-on server). On the same 1,000 Task A and 1,200 Task B test items, served answers are identical to
the Hugging Face evaluation on 96.0% and 94.8% of items, and accuracy does not differ (Task A exact match 18.4% in both;
Task B 78.4% against 78.7%). Throughput on the T4 with 8 requests in flight was 1.6 items/s (Task A) and 2.3 items/s
(Task B), with a median latency of 2.4 s and 1.8 s for a single request (one run; details and limits in
[serve/README.md](serve/README.md)). One trap found on the way: left on its defaults the server inherits the model
repository's repetition penalty of 1.05, which lowered Task A valid SMILES from 79.4% to 76.4%; the client and the
launch command now set the safe values explicitly.

## Run the demo

The model needs a GPU, so the demo runs in a free Kaggle T4 session (nothing is hosted). In order:

1. Start the vLLM server with both adapters: [serve/README.md](serve/README.md).
2. Either connect an MCP client to the five tools ([mcp_server/README.md](mcp_server/README.md)), or start the web page
   ([frontend/README.md](frontend/README.md)): upload a molecule drawing or a dose-response plot and read the answer
   with its warning flags.

The tools and the page are tested offline against a scripted model (`make check`); the live run on Kaggle is described
in each README. The adapters are kept in private Hugging Face repositories, so running the demo needs your own copies.

## Data

Four datasets, all reproducible from a fixed seed and described, with their licences and
known limits, in [data/README.md](data/README.md):

| Dataset | What | Size |
|---|---|---|
| `ocsr` | RDKit drawings of real ChEMBL molecules, split by scaffold | 30,000 / 1,000 / 1,000 |
| `ocsr_real` | real patent drawings (USPTO, CLEF, JPO), **evaluation only** | 945 |
| `dose_response` | fully **synthetic** dose-response plots with exact ground truth | 16,000 / 500 / 1,200 questions |
| `free_text` | 200 open questions with rubric facts over the Task B test plots, **evaluation only** | 200 items, 380 facts |

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 is pinned in `.python-version`.

```bash
make sync     # install the pinned dependencies
make check    # lint + tests (what CI runs)
make help     # list all commands, including the data builds
```

Building the datasets is documented in [data/README.md](data/README.md#reproduce).
Training uses free Kaggle GPUs and is not run locally.

## Layout

```
data/        dataset pipeline (download, filter, split, render, generate) and its README
eval/        scoring, inference, the free-text judge, the regression gate; see eval/README.md
train/       QLoRA training script and the packers for Kaggle; see train/README.md
serve/       vLLM launch command and a small client; see serve/README.md
mcp_server/  the five MCP tools and the FastMCP server; see mcp_server/README.md
frontend/    a small Gradio page over the tools; see frontend/README.md
tests/       unit tests, one file per module
CLAUDE.md    working rules and decisions for AI-assisted development in this repo
```

## Licences and data notes

**Base model:** Qwen2.5-VL-3B-Instruct is under the Qwen RESEARCH LICENSE AGREEMENT: non-commercial
(research or evaluation) use only, and anyone redistributing it or a derivative (such as fine-tuned weights) must
include the licence text and the NOTICE line "Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT,
Copyright (c) Alibaba Cloud. All Rights Reserved." This project is a research / portfolio project and inherits
that restriction.

ChEMBL molecules are CC BY-SA 3.0. The real-world OCSR images are third-party and are used for
evaluation only; they are never trained on or redistributed. See [data/README.md](data/README.md).
