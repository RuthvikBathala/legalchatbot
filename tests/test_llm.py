"""Talks to a small local server through the real OpenAI client, on both APIs."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import openai
import pytest
from pydantic import BaseModel

from src.assistant.config import load_settings
from src.assistant.llm import LLM, BrokenOff, LLMError, strict_schema
from src.assistant.tracing import Trace, Usage
from src.assistant.wires import Reply, ToolCall, ToolOutput, ToolSpec

HI = [{"role": "user", "content": "hi"}]
SEARCH = ToolSpec("search", "Search.", {"type": "object", "properties": {}, "required": []})


class Shape(BaseModel):
    ok: bool
    note: str | None = None


# A stand-in for the provider -------------------------------------------------------


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        replies: list = []
        requests: list = []
        paths: list = []

        def log_message(self, *args):
            pass

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            self.requests.append(json.loads(self.rfile.read(size)))
            self.paths.append(self.path)
            status, body, kind = self.replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    Handler.replies, Handler.requests, Handler.paths = [], [], []
    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True).start()
    yield Handler, f"http://127.0.0.1:{http.server_port}/v1"
    http.shutdown()
    http.server_close()


def make_llm(url: str, api: str = "chat", **settings) -> LLM:
    client = openai.OpenAI(api_key="test", base_url=url, max_retries=0, timeout=5)
    options = {"model": "main", "fast_model": "small", "fallback_model": None, "effort": None, "fast_effort": None}
    return LLM(replace(load_settings(), api=api, **(options | settings)), client=client)


def events(items: list[dict]) -> tuple:
    body = "".join(f"data: {json.dumps(item)}\n\n" for item in items) + "data: [DONE]\n\n"
    return 200, body.encode(), "text/event-stream"


def chat(*parts: str, tool_calls=(), finish="stop") -> tuple:
    deltas = [{"content": part} for part in parts] + [{"tool_calls": [call]} for call in tool_calls]
    base = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m"}
    chunks = [{**base, "choices": [{"index": 0, "delta": delta}]} for delta in deltas]
    chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    usage = {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107}
    chunks.append({**base, "choices": [], "usage": usage | {"prompt_tokens_details": {"cached_tokens": 60}}})
    return events(chunks)


def message(text: str) -> dict:
    content = [{"type": "output_text", "text": text, "annotations": []}]
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": content}


def responses(*items: dict, end="completed") -> tuple:
    stream = []
    for index, item in enumerate(items):
        if item["type"] == "message":
            text = {"type": "response.output_text.delta", "item_id": "msg_1", "content_index": 0, "logprobs": []}
            stream.append({**text, "output_index": index, "delta": item["content"][0]["text"], "sequence_number": 1})
        done = {"type": "response.output_item.done", "output_index": index, "item": item, "sequence_number": 2}
        stream.append(done)
    usage = {
        "input_tokens": 100,
        "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 0},
        "output_tokens": 7,
        "output_tokens_details": {"reasoning_tokens": 3},
        "total_tokens": 107,
    }
    response = {"id": "r", "object": "response", "created_at": 1, "status": end, "model": "m", "output": list(items)}
    response |= {"parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "usage": usage}
    stream.append({"type": f"response.{end}", "response": response, "sequence_number": 3})
    return events(stream)


def failure(status: int, text: str) -> tuple:
    return status, json.dumps({"error": {"message": text, "type": "x"}}).encode(), "application/json"


def write(llm: LLM, log=HI, **options) -> tuple[str, Reply, Trace]:
    trace, pieces = Trace(), []
    stream = llm.stream("Rules", log, trace, **options)
    while True:
        try:
            pieces.append(next(stream))
        except StopIteration as done:
            return "".join(pieces), done.value, trace


# Writing, on both APIs ----------------------------------------------------------------


@pytest.mark.parametrize(("api", "path"), [("chat", "/v1/chat/completions"), ("responses", "/v1/responses")])
def test_text_and_token_counts(server, api, path):
    handler, url = server
    handler.replies.append(chat("The ", "law") if api == "chat" else responses(message("The law")))
    text, reply, trace = write(make_llm(url, api))
    assert text == reply.text == "The law"
    assert reply.usage == trace.usage == Usage(input=100, cached=60, output=7)
    assert handler.paths == [path]
    assert handler.requests[0]["model"] == "main"


def test_chat_tool_calls_arrive_in_pieces(server):
    handler, url = server
    pieces = [
        {"index": 0, "id": "a", "type": "function", "function": {"name": "search", "arguments": '{"q": '}},
        {"index": 0, "function": {"arguments": '"tax"}'}},
        {"index": 1, "id": "b", "type": "function", "function": {"name": "search", "arguments": "{}"}},
    ]
    handler.replies.append(chat(tool_calls=pieces, finish="tool_calls"))
    _, reply, _ = write(make_llm(url), tools=[SEARCH])
    assert reply.tool_calls == [ToolCall("a", "search", '{"q": "tax"}'), ToolCall("b", "search", "{}")]
    assert handler.requests[0]["tools"][0]["function"]["name"] == "search"


@pytest.mark.parametrize("index", [{"index": 0}, {}])
def test_calls_that_are_not_numbered_stay_apart(server, index):
    handler, url = server
    pieces = [
        {**index, "id": name, "type": "function", "function": {"name": "search", "arguments": f'{{"q": "{name}"}}'}}
        for name in ("a", "b", "c")
    ]
    handler.replies.append(chat(tool_calls=pieces, finish="tool_calls"))
    _, reply, _ = write(make_llm(url), tools=[SEARCH])
    assert [(c.id, c.arguments) for c in reply.tool_calls] == [(n, f'{{"q": "{n}"}}') for n in ("a", "b", "c")]


def test_a_signature_on_a_call_goes_back_with_it(server):
    """Gemini refuses the next request without it."""
    handler, url = server
    signed = {"extra_content": {"google": {"thought_signature": "sealed"}}}
    call = {"index": 0, "id": "a", "type": "function", "function": {"name": "search", "arguments": "{}"}}
    handler.replies += [chat(tool_calls=[call | signed], finish="tool_calls"), chat("Done")]
    llm = make_llm(url)
    _, reply, _ = write(llm, tools=[SEARCH])
    write(llm, [*HI, reply, ToolOutput("a", "found it")], tools=[SEARCH])
    function = {"name": "search", "arguments": "{}"}
    assert handler.requests[1]["messages"][2]["tool_calls"] == [
        {"id": "a", "type": "function", "function": function} | signed
    ]


def over_the_limit(text: str = "Please retry in 0.01s.") -> tuple:
    return 429, json.dumps([{"error": {"code": 429, "message": text}}]).encode(), "application/json"


def test_it_waits_when_the_provider_says_how_long(server, monkeypatch):
    waits = []
    monkeypatch.setattr("src.assistant.llm.time.sleep", waits.append)
    handler, url = server
    handler.replies += [over_the_limit("Please retry in 20.5s."), chat("Hello")]
    text, _, trace = write(make_llm(url))
    assert text == "Hello" and waits == [21.5] and "wait" in [span.name for span in trace.spans]

    for too_long in ("Please retry in 50s.", "Please try again in 2m1.5s.", "Slow down."):
        handler.replies.append(over_the_limit(too_long))
        with pytest.raises(LLMError, match="busy"):
            write(make_llm(url))
    handler.replies += [over_the_limit("Please retry in 20s.")] * 2
    with pytest.raises(LLMError, match="busy"):
        write(make_llm(url))
    assert waits == [21.5, 21.0]  # the second wait would have been too much


def test_a_daily_limit_is_not_called_busy(server):
    """ "Try again in a few minutes" would be wrong for the rest of the day."""
    handler, url = server
    handler.replies.append(failure(429, "Quota exceeded. Please retry in 13h48m0.8s."))
    with pytest.raises(LLMError, match="tomorrow"):
        write(make_llm(url))
    assert len(handler.requests) == 1


def test_a_spare_model_is_tried_before_waiting(server, monkeypatch):
    monkeypatch.setattr("src.assistant.llm.time.sleep", lambda seconds: pytest.fail("waited"))
    handler, url = server
    handler.replies += [over_the_limit(), chat("Hello")]
    assert write(make_llm(url, fallback_model="spare"))[0] == "Hello"
    assert [r["model"] for r in handler.requests] == ["main", "spare"]


def test_a_refused_key_is_named_even_if_google_calls_it_a_bad_request(server):
    handler, url = server
    error = [{"error": {"code": 400, "message": "Please pass a valid API key", "status": "INVALID_ARGUMENT"}}]
    handler.replies.append((400, json.dumps(error).encode(), "application/json"))
    with pytest.raises(LLMError, match="key was refused"):
        write(make_llm(url, fallback_model="spare"))
    assert len(handler.requests) == 1


def test_chat_history_with_tools(server):
    handler, url = server
    handler.replies.append(chat("Done"))
    log = [*HI, Reply(tool_calls=[ToolCall("a", "search", "{}")]), ToolOutput("a", "found it")]
    write(make_llm(url), log, tools=[SEARCH], use_tools=False)
    sent = handler.requests[0]
    assert [m["role"] for m in sent["messages"]] == ["system", "user", "assistant", "tool"]
    assert sent["messages"][3] == {"role": "tool", "tool_call_id": "a", "content": "found it"}
    assert sent["tool_choice"] == "none" and sent["tools"]


def test_responses_keep_nothing_and_carry_the_reasoning_along(server):
    handler, url = server
    reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "sealed"}
    call = {"type": "function_call", "id": "fc_1", "call_id": "a", "name": "search", "arguments": "{}"}
    handler.replies += [responses(reasoning, call), responses(message("Done"))]
    llm = make_llm(url, "responses", effort="medium")
    _, reply, _ = write(llm, tools=[SEARCH], cache_key="k")
    assert reply.tool_calls == [ToolCall("a", "search", "{}")]
    write(llm, [*HI, reply, ToolOutput("a", "found it")], tools=[SEARCH], cache_key="k")

    first, second = handler.requests
    assert first["store"] is False and first["include"] == ["reasoning.encrypted_content"]
    assert first["reasoning"] == {"effort": "medium"} and first["prompt_cache_key"] == "k"
    assert first["tools"][0]["strict"] is True
    assert second["input"][1]["encrypted_content"] == "sealed"
    assert second["input"][2]["call_id"] == "a"
    assert second["input"][3] == {"type": "function_call_output", "call_id": "a", "output": "found it"}


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_running_out_of_room_is_noticed(server, api):
    handler, url = server
    cut = chat("The l", finish="length") if api == "chat" else responses(message("The l"), end="incomplete")
    handler.replies.append(cut)
    assert write(make_llm(url, api))[1].truncated


# Structured replies --------------------------------------------------------------------


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_a_structured_reply_uses_the_fast_model_and_a_strict_schema(server, api):
    handler, url = server
    handler.replies.append(chat('{"ok": true}') if api == "chat" else responses(message('{"ok": true}')))
    assert make_llm(url, api).parse("s", HI, Shape, Trace()) == Shape(ok=True)
    sent = handler.requests[0]
    assert sent["model"] == "small"
    wanted = sent["response_format"]["json_schema"] if api == "chat" else sent["text"]["format"]
    assert wanted["strict"] is True
    assert wanted["schema"]["required"] == ["ok", "note"] and wanted["schema"]["additionalProperties"] is False


def test_services_without_schemas_get_it_in_the_prompt(server):
    handler, url = server
    handler.replies += [failure(400, "json_schema not supported"), chat('{"ok": true}'), chat('{"ok": false}')]
    llm = make_llm(url)
    assert llm.parse("s", HI, Shape, Trace()).ok
    assert not llm.parse("s", HI, Shape, Trace()).ok  # it doesn't try the schema again
    assert [r["response_format"]["type"] for r in handler.requests] == ["json_schema", "json_object", "json_object"]
    assert "JSON schema" in handler.requests[1]["messages"][0]["content"]


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_a_model_that_does_not_reason_is_not_asked_to(server, api):
    handler, url = server
    good = chat("Hello") if api == "chat" else responses(message("Hello"))
    handler.replies += [failure(400, "Unsupported parameter: reasoning effort"), good, good]
    llm = make_llm(url, api, effort="low")
    assert write(llm)[0] == write(llm)[0] == "Hello"
    asked = [bool({"reasoning", "include", "reasoning_effort"} & set(request)) for request in handler.requests]
    assert asked == [True, False, False]


def test_other_bad_requests_are_not_repeated(server):
    handler, url = server
    handler.replies.append(failure(400, "context too long"))
    with pytest.raises(LLMError):
        write(make_llm(url, "responses", effort="low"))
    assert len(handler.requests) == 1


def test_a_reply_that_does_not_fit_is_corrected_once(server):
    handler, url = server
    handler.replies += [chat('{"ok": "maybe"}'), chat('{"ok": true}')]
    assert make_llm(url).parse("s", HI, Shape, Trace()).ok
    assert "didn't fit the schema: ok:" in handler.requests[1]["messages"][-1]["content"]
    handler.replies += [chat("no"), chat("[1]")]
    with pytest.raises(LLMError, match="reword"):
        make_llm(url).parse("s", HI, Shape, Trace())


def test_strict_schema_reaches_nested_shapes():
    class Outer(BaseModel):
        title: str = "x"
        items: list[Shape]

    schema = strict_schema(Outer)
    assert schema["required"] == ["title", "items"]
    assert schema["$defs"]["Shape"]["additionalProperties"] is False
    assert "default" not in schema["properties"]["title"]


# When it goes wrong -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "shown"),
    [(401, "key was refused"), (404, "model isn't available"), (429, "busy"), (500, "Something went wrong")],
)
@pytest.mark.parametrize("api", ["chat", "responses"])
def test_errors_never_leak_details(server, caplog, api, status, shown):
    handler, url = server
    handler.replies += [failure(status, "secret detail sk-12345")] * 3
    with pytest.raises(LLMError, match=shown) as caught:
        write(make_llm(url, api))
    assert "sk-12345" not in str(caught.value) + caplog.text


def test_unreachable_server():
    with pytest.raises(LLMError, match="couldn't be reached"):
        write(make_llm("http://127.0.0.1:9/v1"))


def test_a_failure_inside_the_stream(server):
    handler, url = server
    broken = events([{"type": "error", "code": "x", "message": "secret", "sequence_number": 1}])
    handler.replies += [broken] * 3
    with pytest.raises(LLMError) as caught:
        write(make_llm(url, "responses"))
    assert "secret" not in str(caught.value) and len(handler.requests) == 3
    handler.replies += [broken, responses(message("Hello"))]
    assert write(make_llm(url, "responses"))[0] == "Hello"


def cut_off(reply: tuple, keep: int) -> tuple:
    """The same stream, but the connection stops after a few events. Gemini really does this."""
    return reply[0], b"\n\n".join(reply[1].split(b"\n\n")[:keep]) + b"\n\n", reply[2]


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_half_an_answer_is_never_taken_for_a_whole_one(server, api):
    handler, url = server
    if api == "chat":
        half = cut_off(chat("You may claim, ", "unless you are a manager."), 1)
    else:
        delta = {"type": "response.output_text.delta", "delta": "You may claim, ", "item_id": "a", "output_index": 0}
        half = events([delta | {"content_index": 0, "sequence_number": 1, "logprobs": []}])
    handler.replies.append(half)
    with pytest.raises(BrokenOff):  # part of it has been shown, so whoever shows it has to start again
        write(make_llm(url, api))


def test_data_that_breaks_off_is_asked_for_again(server):
    handler, url = server
    handler.replies += [cut_off(chat('{"ok": ', "true}"), 1), chat('{"ok": true, "note": null}')]
    assert make_llm(url).parse("s", HI, Shape, Trace()).ok
    assert len(handler.requests[1]["messages"]) == 2  # a clean start, not a correction


def test_a_reply_stopped_by_a_filter_counts_as_cut_short(server):
    handler, url = server
    handler.replies.append(chat("You may claim", finish="content_filter"))
    assert write(make_llm(url))[1].truncated


NO_CREDIT = {"message": "secret", "type": "insufficient_quota", "param": None, "code": "credit_balance_exhausted"}


@pytest.mark.parametrize(
    "reply",
    [
        (429, json.dumps({"error": NO_CREDIT}).encode(), "application/json"),
        events([{"type": "error", "error": NO_CREDIT, "sequence_number": 1}]),  # how OpenAI really sends it
    ],
)
def test_an_empty_account_is_named_and_not_tried_on_another_model(server, reply):
    handler, url = server
    handler.replies.append(reply)
    with pytest.raises(LLMError, match="out of credit"):
        write(make_llm(url, "responses", fallback_model="spare"))
    assert len(handler.requests) == 1


def test_a_model_that_fails_inside_the_stream_is_replaced(server):
    handler, url = server
    busy = {"type": "error", "code": "rate_limit_exceeded", "message": "x", "sequence_number": 1}
    handler.replies += [events([busy]), responses(message("Hello"))]
    assert write(make_llm(url, "responses", fallback_model="spare"))[0] == "Hello"


@pytest.mark.parametrize("status", [404, 429, 503])
def test_another_model_takes_over(server, status):
    handler, url = server
    handler.replies += [failure(status, "down"), chat("Hello")]
    text, reply, trace = write(make_llm(url, fallback_model="spare"))
    assert text == "Hello" and reply.model == "spare"
    assert [r["model"] for r in handler.requests] == ["main", "spare"]
    assert [bool(span.error) for span in trace.spans] == [True, False]


def test_a_refused_key_is_not_tried_on_another_model(server):
    handler, url = server
    handler.replies.append(failure(401, "no"))
    with pytest.raises(LLMError, match="refused"):
        write(make_llm(url, fallback_model="spare"))
    assert len(handler.requests) == 1


def test_another_model_gets_no_reasoning_it_cannot_read(server):
    handler, url = server
    call = ToolCall("a", "search", "{}")
    old = Reply(tool_calls=[call], model="main", raw=[{"type": "reasoning", "encrypted_content": "sealed"}])
    handler.replies += [failure(503, "down"), responses(message("Hello"))]
    write(make_llm(url, "responses", fallback_model="spare"), [*HI, old, ToolOutput("a", "x")], tools=[SEARCH])
    assert "sealed" in json.dumps(handler.requests[0]["input"])
    assert "sealed" not in json.dumps(handler.requests[1]["input"])
    assert handler.requests[1]["input"][1]["type"] == "function_call"
