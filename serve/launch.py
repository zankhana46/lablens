"""The exact `vllm serve` command we measured, as a function (so notebooks and tests share it).

    import subprocess
    from launch import server_command
    subprocess.Popen(server_command("/kaggle/working/hub_a", "/kaggle/working/hub_b"))

Needs vLLM on a GPU machine (a free Kaggle T4 worked); nothing here imports vLLM.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from infer import MAX_TOKENS, MIN_TOKENS, MODEL_ID, MODEL_REVISION, PIXELS_PER_TOKEN  # noqa: E402

PORT = 8000
MAX_MODEL_LEN = 4096
GPU_MEMORY_UTILIZATION = 0.85
LORA_RANK = 16


def server_command(adapter_a: str, adapter_b: str, port: int = PORT) -> list[str]:
    """Serve the pinned base model plus both adapters, with the same image limits as training and evaluation.

    `--generation-config vllm` stops the server from adopting the model repo's repetition penalty of 1.05; requests
    should still set their own sampling settings (see client.py)."""
    return [
        "vllm",
        "serve",
        MODEL_ID,
        "--revision",
        MODEL_REVISION,
        "--dtype",
        "float16",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--generation-config",
        "vllm",
        "--enable-lora",
        "--max-lora-rank",
        str(LORA_RANK),
        "--lora-modules",
        f"task_a={adapter_a}",
        f"task_b={adapter_b}",
        "--limit-mm-per-prompt",
        '{"image":1}',
        "--mm-processor-kwargs",
        f'{{"min_pixels":{MIN_TOKENS * PIXELS_PER_TOKEN},"max_pixels":{MAX_TOKENS * PIXELS_PER_TOKEN}}}',
        "--port",
        str(port),
    ]
