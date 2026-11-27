.PHONY: help sync test lint format check gate-verify gate data-ocsr data-real data-dose data-free-text label-sheet pack-judge pack-train pack-code pack-eval

help:  ## list the available commands
	@grep -E '^[a-z-]+:.*## ' Makefile | sed 's/:.*## /\t/'

sync:  ## install the pinned dependencies
	uv sync

test:  ## run the unit tests (the frontend group is added so the Gradio page is tested too)
	uv run --group frontend pytest

lint:  ## static checks (no changes made)
	uv run ruff check .
	uv run ruff format --check .

format:  ## fix import order and formatting in place
	uv run ruff check . --fix
	uv run ruff format .

gate-verify:  ## frozen baselines still match their golden datasets
	uv run python eval/gate.py verify

check: lint test gate-verify  ## everything CI runs

gate:  ## regression check: make gate RUN=results/<run> BASELINE=results/baselines/<name>.json
	uv run python eval/gate.py check --run $(RUN) --baseline $(BASELINE)

data-ocsr:  ## Task A: filter, split, render (needs data/raw/ from download_chembl.py)
	uv run python data/filter_molecules.py
	uv run python data/split.py
	uv run python data/generate_ocsr.py

data-real:  ## real-world OCSR evaluation set (downloads from Hugging Face)
	uv run python data/download_real_ocsr.py
	uv run python data/build_real_ocsr.py

data-dose:  ## Task B: synthetic dose-response plots
	uv run python data/generate_dose_response.py

data-free-text:  ## free-text questions + rubrics over the Task B test plots (needs data-dose first)
	uv run python data/build_free_text.py

label-sheet:  ## HTML sheet for hand-labeling 40 free-text answers (build/label_sheet.html)
	uv run python eval/label_sheet.py --predictions results/base_free_text/predictions.jsonl

PREDICTIONS ?= results/base_free_text/predictions.jsonl

pack-judge:  ## tiny zip for the Kaggle judge run: judge.py + free-text set + answers; PREDICTIONS=... picks the answers (build/judge_pack.zip)
	mkdir -p build && rm -f build/judge_pack.zip
	zip -j -q build/judge_pack.zip eval/judge.py data/datasets/free_text/test.jsonl data/datasets/free_text/calibration_ids.json $(PREDICTIONS)
	@unzip -l build/judge_pack.zip | tail -6

pack-train:  ## zip the first 8,000 training examples per task + images for Kaggle (build/train_pack.zip)
	uv run python train/pack_train.py

pack-code:  ## tiny zip of what Kaggle runs: training, inference, serving, MCP server, web page, and the metrics the About tab shows (build/code_pack.zip)
	mkdir -p build && rm -f build/code_pack.zip
	zip -j -q build/code_pack.zip train/train_qlora.py eval/infer.py serve/launch.py serve/client.py \
		eval/parsing.py eval/schemas.py mcp_server/tools.py mcp_server/server.py mcp_server/observe.py mcp_server/guardrails.py \
		frontend/app.py frontend/views.py
	zip -q build/code_pack.zip results/main_a_test/metrics.json results/main_a_real/metrics.json results/main_b_test/metrics.json \
		results/main_a_test/run_meta.json results/main_b_test/run_meta.json
	@unzip -l build/code_pack.zip | tail -5

pack-eval:  ## zip the test sets and their images for upload to Kaggle (build/eval_pack.zip)
	uv run python eval/pack_eval.py
