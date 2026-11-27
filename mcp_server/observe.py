"""Tracing for the MCP tools: what each tool call did, how long it took, and whether its answer passed the checks.

Every tool call is one trace; every model call inside it is a step. Records go to a local JSONL file (always) and to
Langfuse (only when its keys are in the environment). A trace holds:
  tool, timings, outcome, flags, the model calls (model, prompt, seconds, finish reason, truncated, answer LENGTH)
  and sanitised inputs: for an image only its file NAME, a 12-character content hash and its size.
It never holds image bytes, directory paths, the model's answer text, or any key.

Tracing must never break a tool: a sink that raises is reported on stderr and skipped.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from client import Reply

HASH_CHARS = 12
MAX_HASHED_BYTES = 10 * 1024 * 1024  # matches the image size limit; bigger files are not read here
ERROR_CHARS = 200


def describe_image(path_text: str, prefix: str = "image") -> dict:
    """What a trace may say about an image: its file name, a short content hash and its size. Never raises."""
    path = Path(path_text).expanduser()
    out: dict[str, Any] = {f"{prefix}_file": path.name}
    try:
        size = path.stat().st_size
        out[f"{prefix}_bytes"] = size
        if size <= MAX_HASHED_BYTES:
            out[f"{prefix}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()[:HASH_CHARS]
    except OSError:
        out[f"{prefix}_unreadable"] = True
    return out


class Sink:
    """Where trace events go. The default methods do nothing, so a sink only implements what it needs."""

    def start_tool(self, tool: str, inputs: dict) -> Any:
        return None

    def start_model_call(self, tool_handle: Any, model: str, question: str) -> Any:
        return None

    def end_model_call(self, call_handle: Any, call: dict) -> None:
        pass

    def end_tool(self, tool_handle: Any, record: dict) -> None:
        pass


class JsonlSink(Sink):
    """One line per tool call in a local file."""

    def __init__(self, path: Path):
        self.path, self._lock = Path(path), threading.Lock()

    def end_tool(self, tool_handle: Any, record: dict) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(record) + "\n")


class LangfuseSink(Sink):
    """Sends the same trace to Langfuse as a tool observation with one generation per model call."""

    def __init__(self, client: Any):
        self.client = client

    def start_tool(self, tool: str, inputs: dict) -> Any:
        return self.client.start_observation(name=tool, as_type="tool", input=inputs)

    def start_model_call(self, tool_handle: Any, model: str, question: str) -> Any:
        return tool_handle.start_observation(name=f"model:{model}", as_type="generation", model=model, input=question)

    def end_model_call(self, call_handle: Any, call: dict) -> None:
        metadata = {k: v for k, v in call.items() if k not in ("model", "input")}
        extra = {"level": "ERROR", "status_message": call["error"]} if call.get("error") else {}
        call_handle.update(metadata=metadata, **extra)
        call_handle.end()

    def end_tool(self, tool_handle: Any, record: dict) -> None:
        metadata = {k: record[k] for k in ("trace_id", "duration_s", "model_calls")}
        output = {"outcome": record["outcome"], "flags": record["flags"]}
        if record["outcome"] == "error":
            output.update(error_type=record["error_type"], error=record["error"])
        tool_handle.update(output=output, metadata=metadata)
        tool_handle.end()
        self.client.flush()


def _safe(sink: Sink, method: str, *args: Any) -> Any:
    try:
        return getattr(sink, method)(*args)
    except Exception as err:  # tracing must never break a tool call
        print(f"trace sink {type(sink).__name__}.{method} failed: {err!r}", file=sys.stderr)
        return None


class Span:
    """One tool call being traced."""

    def __init__(self, sinks: Sequence[Sink], tool: str, inputs: dict):
        self.sinks, self.tool, self.inputs = list(sinks), tool, inputs
        self.trace_id = uuid.uuid4().hex
        self.flags: list[str] = []
        self.error: BaseException | None = None
        self.model_calls: list[dict] = []
        self._lock = threading.Lock()
        self._started_at = datetime.now(UTC)
        self._started = time.perf_counter()
        self._handles = [_safe(sink, "start_tool", tool, inputs) for sink in self.sinks]

    def wrap(self, ask: Callable) -> Callable:
        """An `ask` that records every model call it makes (safe to call from several threads)."""

        def recorded(model: str, path: Path, question: str) -> Reply:
            handles = [
                _safe(s, "start_model_call", h, model, question) for s, h in zip(self.sinks, self._handles, strict=True)
            ]
            started = time.perf_counter()
            call: dict[str, Any] = {"model": model, "input": question}
            try:
                reply = ask(model, path, question)
            except Exception as err:
                call.update(seconds=round(time.perf_counter() - started, 3), error=type(err).__name__)
                self._end_call(handles, call)
                raise
            call.update(
                seconds=round(time.perf_counter() - started, 3),
                finish_reason=reply.finish_reason,
                truncated=reply.truncated,
                output_chars=len(reply.text),
            )
            self._end_call(handles, call)
            return reply

        return recorded

    def _end_call(self, handles: list, call: dict) -> None:
        with self._lock:
            self.model_calls.append(call)
        for sink, handle in zip(self.sinks, handles, strict=True):
            _safe(sink, "end_model_call", handle, call)

    def record(self) -> dict:
        error = self.error
        return {
            "trace_id": self.trace_id,
            "tool": self.tool,
            "started_at": self._started_at.isoformat(timespec="milliseconds"),
            "duration_s": round(time.perf_counter() - self._started, 3),
            "inputs": self.inputs,
            "model_calls": self.model_calls,
            "outcome": "error" if error else "ok",
            "error_type": type(error).__name__ if error else None,
            "error": str(error)[:ERROR_CHARS] if error else None,
            "flags": list(self.flags),
        }

    def finish(self) -> None:
        record = self.record()
        for sink, handle in zip(self.sinks, self._handles, strict=True):
            _safe(sink, "end_tool", handle, record)


class Tracer:
    def __init__(self, sinks: Sequence[Sink] = ()):
        self.sinks = list(sinks)

    @contextmanager
    def span(self, tool: str, inputs: dict) -> Iterator[Span]:
        span = Span(self.sinks, tool, inputs)
        try:
            yield span
        except BaseException as err:
            span.error = err
            raise
        finally:
            span.finish()


def build_tracer(env: dict[str, str], trace_file: Path, langfuse_factory: Callable[[], Any] | None = None) -> Tracer:
    """The local file always; Langfuse too when both of its keys are set and the credentials check out."""
    sinks: list[Sink] = [JsonlSink(trace_file)]
    if env.get("LANGFUSE_PUBLIC_KEY") and env.get("LANGFUSE_SECRET_KEY"):
        try:
            if langfuse_factory is None:
                from langfuse import Langfuse

                langfuse_factory = Langfuse  # reads the keys (and LANGFUSE_HOST) from the environment itself
            client = langfuse_factory()
            if client.auth_check():
                sinks.append(LangfuseSink(client))
            else:
                print("Langfuse keys were rejected; tracing to the local file only", file=sys.stderr)
        except Exception as err:
            print(f"Langfuse is not available ({err!r}); tracing to the local file only", file=sys.stderr)
    return Tracer(sinks)
