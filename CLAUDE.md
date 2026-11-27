# LabLens

QLoRA fine-tune of Qwen2.5-VL-3B-Instruct on two tasks, served with vLLM and exposed
through an MCP server, with an eval harness, tracing and guardrails.
- Task A: molecule image -> SMILES
- Task B: dose-response plot QA -> JSON

Status lives in the milestone list below; details of the data are in data/README.md.

## How we work (read first)
- Collaborative and step by step. The user wants to understand every file and decision.
  Explain a file's purpose and design before writing it; explain concepts as they come up
  (user knows some chemistry, has never fine-tuned). Do not batch-build.
- One milestone at a time; summarize at the end of each.
- Never fabricate results. Every number in a README or report comes from results/ or a manifest.
- Ask before anything that costs money or long GPU time (paid API eval over ~$5, training over ~1 hour).
- Compute must be free: Kaggle (T4/P100, fp16 only, no bf16) plus Hugging Face for hosting.
- Never commit secrets: use .env, keep .env.example current.
- The user makes the git commits. Do not commit unless asked.
- Verify library APIs against current docs and pin versions. If a spec choice is impossible,
  stop, explain, and propose the closest alternative.

## Commands
- Setup: `uv sync` (Python 3.11 pinned in .python-version)
- Tests: `uv run pytest` (pythonpath is data/ and eval/, so tests import modules by bare name)
- Data pipeline: see "Reproduce" in data/README.md
- Add a dependency: `uv add <pkg>`, then explain why to the user

## Layout
- eval/*.py: scoring and inference (see eval/README.md); torch/transformers live in the optional `model` dependency group (`uv run --group model ...`)
- train/*.py: QLoRA training (train_qlora.py) and the Kaggle packers; see train/README.md. Adapters are never committed (.gitignore)
- serve/*.py: vLLM launch command (launch.py) and the client the MCP server will use (client.py); see serve/README.md
- mcp_server/*.py: tools.py (pure logic, takes an `ask` callable so tests need no GPU) and server.py (FastMCP wiring); see mcp_server/README.md
- data/*.py: pipeline scripts (download, filter, split, render, generate); data/configs/*.yaml
- data/datasets/<task>/{train,val,test}.jsonl + manifest.json (hashed); data/images/ is git-ignored
- tests/: one test file per module, alongside the code it covers

## Conventions
- Small typed functions, tests alongside. Frozen dataclasses for specs and configs.
- Determinism: every random choice comes from a seeded `random.Random` keyed by item id,
  drawn in a fixed order; adding a knob must not reshuffle existing items.
- Ground truth comes from true generator parameters, never from fits to noisy data.
- Scripts run from the repo root; use `sys.path.insert(0, "data")` in ad-hoc scripts (`python -I` ignores PYTHONPATH).

## Decisions and their reasons
- rdkit is pinned to 2026.9.1: 2026.09.2 breaks MurckoDecompose ("bad any cast").
- Task A split is by Bemis-Murcko scaffold (no scaffold leaks between train/val/test).
- Real-world OCSR images (USPTO/CLEF/JPO) are evaluation only: third-party, licence unclear, never trained on or committed. Their ground-truth labels
  (data/datasets/ocsr_real/test.jsonl) are git-ignored too and rebuilt by `make data-real`; eval/gate.py REGENERABLE makes `verify` fall back to the manifest hash.
- Task B is fully synthetic; it is NOT from ChEMBL. IC50 questions are cannot_determine when the true IC50 is outside the plotted range (~8%).
- Task B has no 10-fold dilutions: 8+ points would exceed the 3-6 decade limit.
- IC50 on molar axes is written in scientific notation; switch to decimals (and regenerate, ~3 min) if the model fails on it.
- Base model licence is the Qwen RESEARCH LICENSE (non-commercial). Any published adapter/weights must ship the licence
  text and the NOTICE line (see README). Pinned base revision: 66285546d2b821cf421d4f5eb2576359d3770cd3.
- Inference defaults that silently change results: the model repo ships do_sample=true, temperature=1e-6 and
  repetition_penalty=1.05. Always override to greedy with penalty 1.0, and record decoding settings in every run.
- Free-text eval: rubric facts from true parameters; tolerances ratio x2, plateau +-5 (tightened after seeing constant-guess pass rates, see data/README.md). Judge is only trusted with its measured agreement against the 40 hand-labeled items (results/labels.json, corrections logged inside).
- Fine-tune: two adapters, one per task, trained in parallel (one T4 each). QLoRA (4-bit NF4, fp16 compute) on the language
  layers only (r=16, alpha=32), answer-only loss, 4,000 examples per task, 1 epoch. Vision-side LoRA deferred so vLLM can serve the adapters.
  Adapters are evaluated unmerged on the fp16 base. Checkpoints and final adapters live in private Hub repos
  zankhana4602/lablens-task-a and lablens-task-b (HF token only as a Kaggle Secret named HF_TOKEN). Frontier-API baseline skipped.
- Fine-tuned results (results/main_*): Task A exact 18.4% synthetic but 6.2% on real patent drawings (training was synthetic only);
  Task B strict 78.4% with IC50 the weak type (55.8%, mostly near-misses); free-text judged score up ~21 points but the judge is
  only calibrated on base-model answers. An 8,000-example run is optional and was not done.
- Serving: vLLM serves the base model and both LoRA adapters (task_a, task_b). The server must start with
  `--generation-config vllm` AND every request must set temperature 0 and repetition_penalty 1.0: the model repo's default
  penalty 1.05 costs ~3 points of Task A validity. Served accuracy matches Hugging Face (results/vllm_*_test_rp1 vs main_*_test);
  results/vllm_*_test (without the fix) are kept only as the record of that bug.
- MCP: five tools (image_to_smiles, analyze_dose_response, ask_figure, compare_molecules, model_info). Answers are checked (RDKit; strict Task B schemas) and
  failures are returned as valid=false, never repaired. Prompts are copies of the training prompts, pinned by a test against the real dataset questions
  (they go through str.format: the templates use doubled braces). model_info reads accuracy from results/, no numbers hardcoded. fastmcp lives in the `mcp`
  dependency group, installed by default so CI runs the server tests.
- Frontend (not in the original eight milestones; user wanted it): frontend/ is a Gradio page that is an MCP client (calls the tools through
  create_server in-process, so it shows the same flags and writes the same traces). Runs live inside the Kaggle session next to vLLM with a temporary
  public link for the page only (never the vLLM server); optional DEMO_PASSWORD from a Kaggle Secret; queue 8, 2 at once. gradio is in the optional
  `frontend` group; `make test` adds it so CI covers the page. Replay mode on the Mac was not chosen. On Kaggle run `pip install gradio>=6.32.0` after vllm.
- Observability/guardrails (mcp_server/observe.py, guardrails.py): every tool call is traced to traces/mcp_trace.jsonl (git-ignored) and, only if
  LANGFUSE_PUBLIC_KEY/SECRET_KEY are set (Kaggle Secrets, never files), to Langfuse. Traces hold no image bytes, directory paths, answer text or keys.
  Results carry `flags`. Sanity ranges: IC50 1e-13..1e-2 M, max inhibition -25..125 (NOT 0..100: ground truth runs -4.3..105). Flags warn, never alter answers.
- Demo plan: no always-on free server. Use saved snapshots/recordings; for a live presentation, run serving inside a Kaggle session.

## Milestones
1 scaffold (done) - 2 data (done) - 3 eval harness (done: baselines, judge, gate) -
4 fine-tune (done; adapters stay private) - 5 serve (done) - 6 MCP (done, live-checked on Kaggle) - 7 observability + guardrails (done with local traces; the optional Langfuse export was skipped by the user and never used live) -
frontend (Gradio, live in Kaggle) - 8 polish

## Open decisions
- Model cards for the adapters are drafted in build/model_cards/ (licence, NOTICE, Improved using Qwen). Only needed if a Hub repo is ever made public; the user keeps them private and puts only code on public GitHub.
- Optional 8,000-example retrain if IC50 or real-image accuracy matters more.
- Fresh blind holdout labels (30-40 answers from several models, shuffled) to measure the judge without the optimism of v2; completeness-verdict judge fix (read complete/incomplete/unclear, code compares).
