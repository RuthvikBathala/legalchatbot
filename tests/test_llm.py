"""Talks to a small local server through the real OpenAI client."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import openai
import pytest

from src.pipeline.config import load_settings
from src.pipeline.llm import LLM, LLMError


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        replies: list = []
        requests: list = []

        def log_message(self, *args):
            pass

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            self.requests.append(json.loads(self.rfile.read(size)))
            status, body, kind = self.replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    Handler.replies, Handler.requests = [], []
    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield Handler, f"http://127.0.0.1:{http.server_port}/v1"
    http.shutdown()
    http.server_close()


def make_llm(url: str) -> LLM:
    client = openai.OpenAI(api_key="test", base_url=url, max_retries=0, timeout=5)
    return LLM(load_settings(), client=client)


def chat(text: str) -> tuple:
    message = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
    body = {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [message]}
    return 200, json.dumps(body).encode(), "application/json"


def stream(*parts: str) -> tuple:
    lines = []
    for part in parts:
        choice = {"index": 0, "delta": {"content": part}}
        chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice]}
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return 200, "".join(lines).encode(), "text/event-stream"


def failure(status: int, message: str) -> tuple:
    return status, json.dumps({"error": {"message": message, "type": "x"}}).encode(), "application/json"


def test_json_reply(server):
    handler, url = server
    handler.replies.append(chat('{"is_legal": true}'))
    assert make_llm(url).json("Return JSON", [{"role": "user", "content": "hi"}]) == {"is_legal": True}
    sent = handler.requests[0]
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["messages"][0] == {"role": "system", "content": "Return JSON"}


def test_broken_json_is_tried_once_more(server):
    handler, url = server
    handler.replies += [chat("sorry, no"), chat('{"ok": 1}')]
    assert make_llm(url).json("s", []) == {"ok": 1}


def test_broken_json_twice_gives_up_politely(server):
    handler, url = server
    handler.replies += [chat("no"), chat("[1]")]
    with pytest.raises(LLMError, match="reword"):
        make_llm(url).json("s", [])


def test_streaming(server):
    handler, url = server
    handler.replies.append(stream("The ", "law ", "says"))
    assert "".join(make_llm(url).stream("s", [])) == "The law says"


def test_an_empty_stream_is_an_error(server):
    handler, url = server
    handler.replies.append(stream())
    with pytest.raises(LLMError, match="empty"):
        list(make_llm(url).stream("s", []))


@pytest.mark.parametrize(
    ("status", "shown"),
    [(401, "key was refused"), (404, "model isn't available"), (429, "busy"), (500, "Something went wrong")],
)
def test_errors_never_leak_details(server, status, shown):
    handler, url = server
    handler.replies.append(failure(status, "secret detail sk-12345"))
    with pytest.raises(LLMError, match=shown) as caught:
        make_llm(url).json("s", [])
    assert "sk-12345" not in str(caught.value)


def test_unreachable_server():
    with pytest.raises(LLMError, match="couldn't be reached"):
        make_llm("http://127.0.0.1:9/v1").json("s", [])
