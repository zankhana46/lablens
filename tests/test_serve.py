import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from client import (
    ADAPTERS,
    BASE_MODEL,
    SAMPLING,
    Reply,
    ServingError,
    build_request,
    chat,
    guess_mime,
    image_data_url,
    parse_reply,
)
from infer import MODEL_ID, MODEL_REVISION
from launch import server_command


def test_every_request_carries_the_measured_sampling_settings():
    for model in (BASE_MODEL, *ADAPTERS.values()):
        body = build_request(model, b"\x89PNG", "image/png", "q")
        assert body["temperature"] == 0
        assert body["repetition_penalty"] == 1.0  # the model repo's own default (1.05) costs accuracy
        assert body["max_tokens"] == 256
    assert SAMPLING == {"temperature": 0, "repetition_penalty": 1.0, "max_tokens": 256}


def test_request_puts_the_image_before_the_verbatim_question():
    body = build_request("task_a", b"abc", "image/png", "the question")
    parts = body["messages"][0]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[1]["text"] == "the question"
    assert parts[0]["image_url"]["url"] == "data:image/png;base64,YWJj"


def test_unknown_model_is_refused_before_any_network_call():
    with pytest.raises(ValueError, match="unknown model"):
        build_request("task_c", b"x", "image/png", "q")


def test_mime_types(tmp_path):
    assert guess_mime(tmp_path / "a.PNG") == "image/png"
    assert guess_mime(tmp_path / "a.jpeg") == "image/jpeg"
    with pytest.raises(ValueError, match="unsupported image type"):
        guess_mime(tmp_path / "a.gif")
    assert image_data_url(b"", "image/jpeg") == "data:image/jpeg;base64,"


def test_parse_reply_and_truncation_flag():
    ok = parse_reply({"choices": [{"message": {"content": "CCO"}, "finish_reason": "stop"}]}, 1.5)
    assert ok == Reply("CCO", "stop", 1.5) and not ok.truncated
    cut = parse_reply({"choices": [{"message": {"content": "CC"}, "finish_reason": "length"}]}, 0.1)
    assert cut.truncated
    with pytest.raises(ServingError, match="unexpected response"):
        parse_reply({"error": "boom"}, 0.1)


def serve_once(response: dict, status: int = 200):
    """A throwaway local server that records the request it gets and answers with `response`."""
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["path"] = self.path
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_chat_sends_the_request_and_reads_the_answer(tmp_path):
    image = tmp_path / "m.png"
    image.write_bytes(b"png-bytes")
    server, seen = serve_once({"choices": [{"message": {"content": "CCO"}, "finish_reason": "stop"}]})
    try:
        reply = chat(f"http://127.0.0.1:{server.server_port}/", "task_a", image, "what?")
    finally:
        server.shutdown()
    assert reply.text == "CCO" and not reply.truncated
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "task_a" and seen["body"]["repetition_penalty"] == 1.0


def test_server_errors_become_serving_errors(tmp_path):
    image = tmp_path / "m.png"
    image.write_bytes(b"x")
    server, _ = serve_once({"error": "bad"}, status=500)
    try:
        with pytest.raises(ServingError, match="HTTP 500"):
            chat(f"http://127.0.0.1:{server.server_port}", "task_a", image, "q")
    finally:
        server.shutdown()


def test_a_server_that_hangs_up_is_a_serving_error(tmp_path):
    image = tmp_path / "m.png"
    image.write_bytes(b"x")

    class HangUp(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.connection.close()  # no response at all

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), HangUp)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(ServingError, match="lost the connection"):
            chat(f"http://127.0.0.1:{server.server_port}", "task_a", image, "q", timeout=5)
    finally:
        server.shutdown()


def test_an_answer_that_is_not_json_is_a_serving_error(tmp_path):
    image = tmp_path / "m.png"
    image.write_bytes(b"x")

    class Html(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"<html>bad gateway</html>")

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Html)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(ServingError, match="not JSON"):
            chat(f"http://127.0.0.1:{server.server_port}", "task_a", image, "q", timeout=5)
    finally:
        server.shutdown()


def test_unreachable_server_is_a_serving_error(tmp_path):
    image = tmp_path / "m.png"
    image.write_bytes(b"x")
    with pytest.raises(ServingError, match="cannot reach"):
        chat("http://127.0.0.1:1", "task_a", image, "q", timeout=2)


def test_launch_command_keeps_the_pinned_model_and_the_safe_defaults():
    cmd = server_command("/a", "/b")
    assert cmd[:3] == ["vllm", "serve", MODEL_ID]
    assert cmd[cmd.index("--revision") + 1] == MODEL_REVISION
    assert cmd[cmd.index("--generation-config") + 1] == "vllm"  # not the repo's repetition penalty
    assert cmd[cmd.index("--dtype") + 1] == "float16"  # the T4 has no bf16
    assert cmd[cmd.index("--lora-modules") + 1 :][:2] == ["task_a=/a", "task_b=/b"]
    assert json.loads(cmd[cmd.index("--mm-processor-kwargs") + 1]) == {"min_pixels": 50176, "max_pixels": 802816}
    assert cmd[cmd.index("--port") + 1] == "8000"
