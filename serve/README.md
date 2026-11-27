# Serving

One [vLLM](https://github.com/vllm-project/vllm) server holds the base model and both LoRA adapters and picks the adapter
per request by model name: `task_a` (molecule image to SMILES), `task_b` (dose-response plot QA), or the plain base model
`Qwen/Qwen2.5-VL-3B-Instruct`. There is no always-on server: it runs inside a free Kaggle session (a T4) for a demo or a
measurement. The MCP server (next milestone) talks to it through `client.py`.

| File | Job |
|---|---|
| `launch.py` | `server_command(adapter_a, adapter_b)`: the exact `vllm serve` command we measured (pinned base revision, fp16, both adapters, same image limits as training) |
| `client.py` | `chat(base_url, model, image_path, question)`: builds the request, sends it, returns the text. Standard library only |

## Run it (Kaggle, GPU T4 x1, internet on, `HF_TOKEN` secret)

```python
!pip install -q vllm
```
```python
import subprocess, sys
from huggingface_hub import snapshot_download

sys.path.insert(0, "/kaggle/input/datasets/<you>/lablens-code")  # the code dataset made by `make pack-code`
from launch import server_command

files = ["adapter_config.json", "adapter_model.safetensors"]
a = snapshot_download("zankhana4602/lablens-task-a", local_dir="/kaggle/working/hub_a", allow_patterns=files)
b = snapshot_download("zankhana4602/lablens-task-b", local_dir="/kaggle/working/hub_b", allow_patterns=files)
server = subprocess.Popen(server_command(a, b))
```
Startup takes two to four minutes; the server is ready when `GET /health` returns 200. The adapters live in private Hub
repos, so the token is needed to download them (set it from the Kaggle Secret, never in code).

## The one setting that matters

**Every request must set `temperature` 0 and `repetition_penalty` 1.0, and the server must start with
`--generation-config vllm`.** Left alone, `vllm serve` adopts the model repository's own defaults, including
`repetition_penalty` 1.05. On the same 1,000 Task A test items that setting lowered valid SMILES from 79.4% to 76.4% and
changed 62% of the individual outputs (`results/vllm_a_test` against `results/vllm_a_test_rp1`). `client.py` sets both values
on every request and `tests/test_serve.py` checks it. A change to either file should keep that test passing.

## What serving does to accuracy (measured)

The same 1,000 Task A and 1,200 Task B test items, scored with the same scorer, through the server (8 requests in
flight, penalty 1.0) and through the Hugging Face evaluation of the same adapters. Intervals are 95%, paired by item.

| | Hugging Face | vLLM server | Difference |
|---|---|---|---|
| Task A valid SMILES | 79.5% | 79.4% | -0.1 points (-0.6 to +0.4) |
| Task A exact match | 18.4% | 18.4% | 0.0 points (-0.3 to +0.3) |
| Task A mean Tanimoto | 0.508 | 0.508 | 0.000 (-0.003 to +0.003) |
| Task B correct | 78.4% | 78.7% | +0.3 points (0.0 to +0.6) |

Individual outputs are identical on 96.0% of Task A items and 94.8% of Task B items. The rest differ because the two
engines round fp16 arithmetic differently, which occasionally flips a near-tie in greedy decoding; accuracy does not move.

## Speed (measured, one run, free T4)

| | Task A (1,000 items) | Task B (1,200 items) |
|---|---|---|
| Throughput, 8 requests in flight | 1.62 items/s | 2.26 items/s |
| Latency, one request at a time (median) | 2.35 s | 1.75 s |
| Latency under that load (median / 95th percentile) | 4.7 s / 7.6 s | 3.5 s / 4.9 s |
| Errors / truncated answers | 0 / 0 | 0 / 0 |

Numbers come from `results/vllm_{a,b}_test_rp1/run_meta.json` (vLLM 0.34.0). They are one run on one machine, so read
them as the right order of magnitude, not as a benchmark. Most of the time goes to the image, not to the short answers.

## Not covered

- Only Task A and Task B prompts were served and measured, one image per request (`--limit-mm-per-prompt` is 1).
- LoRA was applied to the language layers only, which is what vLLM serves; the vision tower is the base model's.
- No authentication or rate limiting: the server is only meant to live inside one notebook session, never to be exposed.
