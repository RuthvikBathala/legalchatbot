"""The two ways to talk to a model: OpenAI's Responses API and Chat Completions.

Each wire turns our log of a conversation into a request, and the reply back into
text, tool calls and token counts. Nothing outside this file knows which one is in use.
"""

from __future__ import annotations

import re
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from typing import Any

import openai

from .tracing import Usage

MAX_OUTPUT_TOKENS = 12_000  # includes the model's reasoning


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON, exactly as the model wrote it
    extra: dict = field(default_factory=dict, compare=False)  # what the service wants back, like Gemini's signature


@dataclass(frozen=True)
class ToolOutput:
    call_id: str
    text: str


@dataclass
class Reply:
    """One turn of the model."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    truncated: bool = False
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    raw: list[dict] = field(default_factory=list)  # items to hand back unchanged, such as its reasoning


Message = dict[str, str]
LogItem = Message | Reply | ToolOutput
Stream = Generator[str, None, Reply]


@dataclass(frozen=True)
class Request:
    model: str
    system: str
    log: Sequence[LogItem]
    tools: Sequence[ToolSpec] = ()
    use_tools: bool = True  # False keeps the tools listed, so the cached prompt still matches, but bars their use
    schema: tuple[str, dict] | None = None  # (name, JSON schema) the reply must follow
    effort: str | None = None
    cache_key: str | None = None


class ProviderFailed(openai.OpenAIError):
    """The provider reported a failure inside the stream."""

    def __init__(self, code: str | None):
        super().__init__("the response failed")
        self.code = code


def what_it_said(error: openai.APIError) -> str:
    """The provider's own words. The client only finds them if the error has OpenAI's shape. For our eyes only."""
    return f"{error.param} {error.message} {error.body}"


def _about_reasoning(error: openai.BadRequestError) -> bool:
    return bool(re.search(r"reasoning|encrypted|thinking", what_it_said(error), re.IGNORECASE))


class ResponsesWire:
    def __init__(self) -> None:
        self._plain: set[str] = set()  # models that don't reason, and refuse to be asked to

    def stream(self, client: openai.OpenAI, request: Request) -> Stream:
        try:
            return (yield from self._stream(client, request))
        except openai.BadRequestError as error:
            if request.model in self._plain or not _about_reasoning(error):
                raise
            self._plain.add(request.model)
            return (yield from self._stream(client, request))

    def _stream(self, client: openai.OpenAI, request: Request) -> Stream:
        options: dict[str, Any] = {}
        if request.tools:
            options["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": True,
                }
                for t in request.tools
            ]
            options["tool_choice"] = "auto" if request.use_tools else "none"
        if request.schema:
            name, schema = request.schema
            options["text"] = {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}}
        if request.model not in self._plain:
            # Nothing is stored, so the model's (encrypted) reasoning has to travel with us.
            options["include"] = ["reasoning.encrypted_content"]
            if request.effort:
                options["reasoning"] = {"effort": request.effort}
        if request.cache_key:
            options["prompt_cache_key"] = request.cache_key
        events = client.responses.create(
            model=request.model,
            instructions=request.system,
            input=self._input(request),
            max_output_tokens=MAX_OUTPUT_TOKENS,
            store=False,
            stream=True,
            **options,
        )
        reply, ended = Reply(model=request.model), False
        for event in events:
            if event.type in ("response.output_text.delta", "response.refusal.delta"):
                reply.text += event.delta
                yield event.delta
            elif event.type == "response.output_item.done":
                reply.raw.append(event.item.model_dump(mode="json", exclude_unset=True))
                if event.item.type == "function_call":
                    reply.tool_calls.append(ToolCall(event.item.call_id, event.item.name, event.item.arguments))
            elif event.type in ("response.completed", "response.incomplete"):
                ended, reply.truncated = True, event.type == "response.incomplete"
                if used := event.response.usage:
                    cached = used.input_tokens_details.cached_tokens if used.input_tokens_details else 0
                    reply.usage = Usage(used.input_tokens, cached or 0, used.output_tokens)
            elif event.type == "response.failed":
                raise ProviderFailed(event.response.error.code if event.response.error else None)
            elif event.type == "error":
                raise ProviderFailed(event.code)
        if not ended:
            raise ProviderFailed("cut_short")
        return reply

    @staticmethod
    def _input(request: Request) -> list[dict]:
        items: list[dict] = []
        for entry in request.log:
            if isinstance(entry, ToolOutput):
                items.append({"type": "function_call_output", "call_id": entry.call_id, "output": entry.text})
            elif not isinstance(entry, Reply):
                items.append(dict(entry))
            elif entry.raw and entry.model == request.model:
                items += entry.raw
            else:  # another model wrote it, and can't pass on its reasoning
                if entry.text:
                    items.append({"role": "assistant", "content": entry.text})
                items += [
                    {"type": "function_call", "call_id": c.id, "name": c.name, "arguments": c.arguments}
                    for c in entry.tool_calls
                ]
        return items


class ChatWire:
    """Chat Completions, as spoken by Gemini, Groq, vLLM, Ollama, llama.cpp and many others."""

    def __init__(self) -> None:
        self._schemas_work = True
        self._plain: set[str] = set()

    def stream(self, client: openai.OpenAI, request: Request) -> Stream:
        while True:
            try:
                return (yield from self._stream(client, request))
            except openai.BadRequestError as error:
                if request.effort and request.model not in self._plain and _about_reasoning(error):
                    self._plain.add(request.model)
                elif request.schema and self._schemas_work:
                    self._schemas_work = False  # some services only know plain JSON mode
                else:
                    raise

    def _stream(self, client: openai.OpenAI, request: Request) -> Stream:
        options: dict[str, Any] = {}
        system = request.system
        if request.tools:
            options["tools"] = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in request.tools
            ]
            options["tool_choice"] = "auto" if request.use_tools else "none"
        if request.schema:
            name, schema = request.schema
            if self._schemas_work:
                options["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": schema, "strict": True},
                }
            else:
                options["response_format"] = {"type": "json_object"}
                system += f"\n\nReply with one JSON object that follows this JSON schema:\n{schema}"
        if request.effort and request.model not in self._plain:
            options["reasoning_effort"] = request.effort
        chunks = client.chat.completions.create(
            model=request.model,
            messages=[{"role": "system", "content": system}, *self._messages(request.log)],
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
            **options,
        )
        reply, calls, ended = Reply(model=request.model), [], ""
        for chunk in chunks:
            if used := chunk.usage:
                details = used.prompt_tokens_details
                cached = (details.cached_tokens or 0) if details else 0
                reply.usage = Usage(used.prompt_tokens, cached, used.completion_tokens)
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            ended = choice.finish_reason or ended
            for part in choice.delta.tool_calls or []:
                call = next((c for c in calls if c["index"] == part.index), None)
                # Some services number every call 0, or not at all, so a new id is a new call too.
                if call is None or (part.id and call["id"] and part.id != call["id"]):
                    call = {"index": part.index, "id": "", "name": "", "arguments": "", "extra": {}}
                    calls.insert(0, call)  # the latest first, so later pieces find it
                call["id"] = part.id or call["id"]
                call["extra"] |= part.model_extra or {}
                if part.function:
                    call["name"] = part.function.name or call["name"]
                    call["arguments"] += part.function.arguments or ""
            if choice.delta.content:
                reply.text += choice.delta.content
                yield choice.delta.content
        if not ended:  # the connection just stopped, and half an answer about the law can be worse than none
            raise ProviderFailed("cut_short")
        reply.truncated = ended not in ("stop", "tool_calls", "function_call")
        reply.tool_calls = [
            ToolCall(call["id"] or f"call_{i}", call["name"], call["arguments"], call["extra"])
            for i, call in enumerate(reversed(calls))
        ]
        return reply

    @staticmethod
    def _messages(log: Sequence[LogItem]) -> list[dict]:
        messages: list[dict] = []
        for entry in log:
            if isinstance(entry, ToolOutput):
                messages.append({"role": "tool", "tool_call_id": entry.call_id, "content": entry.text})
            elif isinstance(entry, Reply):
                message: dict[str, Any] = {"role": "assistant", "content": entry.text}
                if entry.tool_calls:
                    message["tool_calls"] = [
                        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                        | c.extra
                        for c in entry.tool_calls
                    ]
                messages.append(message)
            else:
                messages.append(dict(entry))
        return messages
