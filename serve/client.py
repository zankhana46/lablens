"""Talk to the vLLM server (OpenAI-compatible chat API) with the settings we measured.

    from client import chat
    reply = chat("http://localhost:8000", "task_a", "molecule.png", PROMPT)

Why the sampling settings are constants and not options: the model repo ships repetition_penalty 1.05, and a server that
falls back to it scores significantly worse (Task A valid SMILES 76.4% instead of 79.4% on the same 1,000 items). Every
request therefore sets temperature 0 and repetition_penalty 1.0 itself. Standard library only.
"""

from __future__ import annotations

import base64
import http.client
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
# adapter name on the server for each task; the base model (no adapter) is also served under its own name
ADAPTERS = {"image_to_smiles": "task_a", "dose_response_qa": "task_b"}
SERVED_MODELS = {BASE_MODEL, *ADAPTERS.values()}
SAMPLING = {"temperature": 0, "repetition_penalty": 1.0, "max_tokens": 256}
MIME_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
TIMEOUT_SECONDS = 180


class ServingError(RuntimeError):
    """The server could not answer (unreachable, or it returned an error)."""


@dataclass(frozen=True)
class Reply:
    text: str
    finish_reason: str  # "stop" = finished; "length" = cut off at max_tokens
    seconds: float

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def guess_mime(path: Path) -> str:
    try:
        return MIME_TYPES[path.suffix.lower()]
    except KeyError:
        raise ValueError(f"unsupported image type {path.suffix!r}; use one of {sorted(MIME_TYPES)}") from None


def image_data_url(image: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(image).decode()}"


def build_request(model: str, image: bytes, mime: str, question: str) -> dict:
    """The JSON body for one question about one image. Sampling settings are always the measured ones."""
    if model not in SERVED_MODELS:
        raise ValueError(f"unknown model {model!r}; the server offers {sorted(SERVED_MODELS)}")
    content = [
        {"type": "image_url", "image_url": {"url": image_data_url(image, mime)}},
        {"type": "text", "text": question},
    ]
    return {"model": model, "messages": [{"role": "user", "content": content}], **SAMPLING}


def parse_reply(payload: dict, seconds: float) -> Reply:
    try:
        choice = payload["choices"][0]
        return Reply(choice["message"]["content"] or "", choice["finish_reason"], seconds)
    except (KeyError, IndexError, TypeError) as err:
        raise ServingError(f"unexpected response from the server: {str(payload)[:200]}") from err


def is_up(base_url: str, timeout: float = 3) -> bool:
    """True if the server answers its health check."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def chat(base_url: str, model: str, image_path: str | Path, question: str, timeout: float = TIMEOUT_SECONDS) -> Reply:
    path = Path(image_path)
    body = build_request(model, path.read_bytes(), guess_mime(path), question)
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as err:
        raise ServingError(f"server returned HTTP {err.code}: {err.read().decode(errors='replace')[:200]}") from err
    except (urllib.error.URLError, TimeoutError) as err:
        raise ServingError(f"cannot reach the server at {base_url}: {err}") from err
    except (OSError, http.client.HTTPException) as err:  # for example the server hanging up mid-request
        raise ServingError(f"lost the connection to the server at {base_url}: {err!r}") from err
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as err:
        raise ServingError(f"the server's answer is not JSON: {raw[:100]!r}") from err
    return parse_reply(payload, time.time() - started)
