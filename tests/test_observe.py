import asyncio
import json
import uuid
from pathlib import Path

import pytest

import tools
from client import Reply, ServingError
from generate_dose_response import TEMPLATES
from observe import JsonlSink, LangfuseSink, Sink, Tracer, build_tracer, describe_image

SECRET_ANSWER = "THE-MODEL-ANSWER-TEXT"


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "private_dir" / "mol.png"
    path.parent.mkdir()
    path.write_bytes(b"image-bytes-123")
    return path


def fake_ask(text="CCO", finish_reason="stop"):
    return lambda model, path, question: Reply(text, finish_reason, 0.1)


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---------------------------------------------------------------- describing inputs


def test_an_image_is_described_by_name_hash_and_size_only(image):
    d = describe_image(str(image))
    assert d["image_file"] == "mol.png" and d["image_bytes"] == 15 and len(d["image_sha256"]) == 12
    assert str(image.parent) not in json.dumps(d)  # no directory path
    assert describe_image(str(image)) == d  # deterministic
    assert describe_image(str(image), "image_b").keys() == {"image_b_file", "image_b_bytes", "image_b_sha256"}


def test_a_missing_or_huge_image_is_described_without_failing(tmp_path, monkeypatch):
    assert describe_image(str(tmp_path / "gone.png")) == {"image_file": "gone.png", "image_unreadable": True}
    big = tmp_path / "big.png"
    big.write_bytes(b"x" * 20)
    monkeypatch.setattr("observe.MAX_HASHED_BYTES", 10)
    assert describe_image(str(big)) == {"image_file": "big.png", "image_bytes": 20}  # too big to read, so no hash


# ---------------------------------------------------------------- the local trace file


def test_a_tool_call_writes_one_complete_record(tmp_path, image):
    trace = tmp_path / "traces" / "t.jsonl"
    tracer = Tracer([JsonlSink(trace)])
    with tracer.span("image_to_smiles", describe_image(str(image))) as span:
        result = tools.image_to_smiles(span.wrap(fake_ask(SECRET_ANSWER)), str(image))
        span.flags = result["flags"]
    (record,) = read_lines(trace)
    assert record["tool"] == "image_to_smiles" and record["outcome"] == "ok" and record["error"] is None
    assert record["flags"] == ["invalid_smiles"]  # the scripted answer is not a SMILES string
    assert len(record["trace_id"]) == 32 and record["duration_s"] >= 0 and record["started_at"].endswith("+00:00")
    (call,) = record["model_calls"]
    assert call["model"] == "task_a" and call["finish_reason"] == "stop" and call["truncated"] is False
    assert call["output_chars"] == len(SECRET_ANSWER) and call["seconds"] >= 0
    assert call["input"] == tools.OCSR_QUESTION  # the prompt (a fixed training prompt) is recorded


def test_a_trace_never_contains_image_paths_or_the_models_answer(tmp_path, image):
    trace = tmp_path / "t.jsonl"
    tracer = Tracer([JsonlSink(trace)])
    with tracer.span("image_to_smiles", describe_image(str(image))) as span:
        tools.image_to_smiles(span.wrap(fake_ask(SECRET_ANSWER)), str(image))
    text = trace.read_text()
    assert SECRET_ANSWER not in text  # only its length is kept
    assert str(image.parent) not in text and "private_dir" not in text  # no directory path
    assert "image-bytes-123" not in text  # no image content
    assert "mol.png" in text  # the file name is kept


def test_a_failed_call_is_recorded_with_its_error_and_still_raises(tmp_path, image):
    trace = tmp_path / "t.jsonl"
    tracer = Tracer([JsonlSink(trace)])

    def down(model, path, question):
        raise ServingError("cannot reach the server")

    with pytest.raises(ServingError), tracer.span("image_to_smiles", {}) as span:
        tools.image_to_smiles(span.wrap(down), str(image))
    (record,) = read_lines(trace)
    assert record["outcome"] == "error" and record["error_type"] == "ServingError"
    assert record["error"] == "cannot reach the server"
    assert record["model_calls"][0]["error"] == "ServingError"


def test_a_rejected_request_is_recorded_without_any_model_call(tmp_path):
    trace = tmp_path / "t.jsonl"
    with pytest.raises(tools.ToolError), Tracer([JsonlSink(trace)]).span("image_to_smiles", {}) as span:
        tools.image_to_smiles(span.wrap(fake_ask()), str(tmp_path / "nope.png"))
    (record,) = read_lines(trace)
    assert record["outcome"] == "error" and record["error_type"] == "ToolError" and record["model_calls"] == []


def test_parallel_model_calls_are_all_recorded(tmp_path, image):
    trace = tmp_path / "t.jsonl"
    answers = {
        TEMPLATES[k].format(name="Compound A"): v
        for k, v in {
            "ic50": '{"status":"ok","compound":"Compound A","ic50":1e-07,"unit":"M"}',
            "max_inhibition": '{"status":"ok","compound":"Compound A","max_inhibition":130.0}',
            "complete": '{"status":"ok","compound":"Compound A","complete":true}',
            "most_potent": '{"status":"ok","most_potent":"B"}',
        }.items()
    }
    with Tracer([JsonlSink(trace)]).span("analyze_dose_response", {}) as span:
        result = tools.analyze_dose_response(
            span.wrap(lambda m, p, q: Reply(answers[q], "stop", 0)), str(image), "Compound A"
        )
        span.flags = result["flags"]
    (record,) = read_lines(trace)
    assert len(record["model_calls"]) == 4 and {c["model"] for c in record["model_calls"]} == {"task_b"}
    assert record["flags"] == ["max_inhibition:implausible_value"]  # 130% is beyond any measurement noise


# ---------------------------------------------------------------- tracing must never break a tool


class BrokenSink(Sink):
    def start_tool(self, tool, inputs):
        raise RuntimeError("start")

    def start_model_call(self, tool_handle, model, question):
        raise RuntimeError("call")

    def end_model_call(self, call_handle, call):
        raise RuntimeError("end call")

    def end_tool(self, tool_handle, record):
        raise RuntimeError("end")


def test_a_sink_that_raises_does_not_break_the_tool_or_the_other_sinks(tmp_path, image, capsys):
    trace = tmp_path / "t.jsonl"
    with Tracer([BrokenSink(), JsonlSink(trace)]).span("image_to_smiles", {}) as span:
        result = tools.image_to_smiles(span.wrap(fake_ask("CCO")), str(image))
    assert result["valid"] is True  # the tool still answered
    assert len(read_lines(trace)) == 1  # the healthy sink still got the record
    assert "BrokenSink" in capsys.readouterr().err  # and the failure was reported, not hidden


# ---------------------------------------------------------------- choosing the sinks


class FakeClient:
    def __init__(self, ok=True, boom=False):
        self.ok, self.boom = ok, boom

    def auth_check(self):
        if self.boom:
            raise OSError("no network")
        return self.ok


def sink_names(tracer):
    return [type(s).__name__ for s in tracer.sinks]


def test_without_keys_only_the_local_file_is_used(tmp_path):
    tracer = build_tracer({}, tmp_path / "t.jsonl", langfuse_factory=lambda: pytest.fail("must not be created"))
    assert sink_names(tracer) == ["JsonlSink"]
    only_one = {"LANGFUSE_PUBLIC_KEY": "pk"}
    assert sink_names(build_tracer(only_one, tmp_path / "t.jsonl", langfuse_factory=lambda: pytest.fail("x"))) == [
        "JsonlSink"
    ]


def test_with_valid_keys_langfuse_is_added(tmp_path):
    env = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}
    tracer = build_tracer(env, tmp_path / "t.jsonl", langfuse_factory=lambda: FakeClient(ok=True))
    assert sink_names(tracer) == ["JsonlSink", "LangfuseSink"]


def test_rejected_or_unreachable_langfuse_falls_back_to_the_local_file(tmp_path, capsys):
    env = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_SECRET_KEY": "sk"}
    assert sink_names(build_tracer(env, tmp_path / "t.jsonl", lambda: FakeClient(ok=False))) == ["JsonlSink"]
    assert sink_names(build_tracer(env, tmp_path / "t.jsonl", lambda: FakeClient(boom=True))) == ["JsonlSink"]
    err = capsys.readouterr().err
    assert "rejected" in err and "not available" in err
    assert "sk" not in err.replace("rejected", "").replace("not available", "").replace("tracing", "")  # no key echoed


# ---------------------------------------------------------------- the real Langfuse SDK, captured offline


def real_langfuse(exporter):
    from langfuse import Langfuse

    # Langfuse keeps one client per public key, so every test needs its own key or it would reuse an earlier exporter
    return Langfuse(
        public_key=f"pk-test-{uuid.uuid4().hex}",
        secret_key="sk-test",
        base_url="http://127.0.0.1:1",
        span_exporter=exporter,
    )


def test_langfuse_receives_a_tool_observation_with_a_generation_per_model_call(image):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    client = real_langfuse(exporter)
    with Tracer([LangfuseSink(client)]).span("image_to_smiles", describe_image(str(image))) as span:
        result = tools.image_to_smiles(span.wrap(fake_ask("CCO")), str(image))
        span.flags = result["flags"]
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert set(spans) == {"image_to_smiles", "model:task_a"}
    root, child = spans["image_to_smiles"], spans["model:task_a"]
    assert (
        root.parent is None and child.parent.span_id == root.context.span_id
    )  # the model call sits inside the tool call
    everything = json.dumps([dict(s.attributes) for s in spans.values()], default=str)
    assert "mol.png" in everything and "private_dir" not in everything and "sk-test" not in everything
    assert "CCO" not in json.dumps(dict(root.attributes), default=str).replace(
        "canonical", ""
    )  # no answer text on the tool span


def test_langfuse_marks_a_failed_model_call_as_an_error(image):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()

    def down(model, path, question):
        raise ServingError("down")

    with (
        pytest.raises(ServingError),
        Tracer([LangfuseSink(real_langfuse(exporter))]).span("image_to_smiles", {}) as span,
    ):
        tools.image_to_smiles(span.wrap(down), str(image))
    attributes = {s.name: dict(s.attributes) for s in exporter.get_finished_spans()}
    assert "ERROR" in json.dumps(attributes["model:task_a"], default=str)


# ---------------------------------------------------------------- through the real server


def test_the_server_traces_each_tool_call_and_returns_the_flags(tmp_path, image):
    from fastmcp import Client

    from server import create_server

    trace = tmp_path / "t.jsonl"
    server = create_server(ask=fake_ask("C1CC(("), tracer=Tracer([JsonlSink(trace)]))

    async def go():
        async with Client(server) as client:
            return await client.call_tool("image_to_smiles", {"image_path": str(image)})

    result = asyncio.run(go())
    assert result.data["flags"] == ["invalid_smiles"]
    (record,) = read_lines(trace)
    assert record["tool"] == "image_to_smiles" and record["flags"] == ["invalid_smiles"]
    assert record["inputs"]["image_file"] == "mol.png" and "private_dir" not in trace.read_text()
