"""The model, behind one small interface.

Every failure becomes an LLMError whose message is safe to show to a visitor.
What people type is never logged.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Sequence
from typing import TypeVar

import httpx2
import openai
from pydantic import BaseModel, ValidationError

from .config import Settings
from .tracing import Trace
from .wires import ChatWire, LogItem, Reply, Request, ResponsesWire, Stream, ToolSpec, what_it_said

log = logging.getLogger("legalchatbot")

Shape = TypeVar("Shape", bound=BaseModel)

# What visitors are told, by what went wrong.
_MESSAGES = {
    "key": "The assistant's API key was refused. The site owner needs to fix this.",
    "credit": "The assistant's account with its AI provider is out of credit. The site owner needs to top it up.",
    "model": "The configured AI model isn't available. The site owner needs to fix this.",
    "used_up": "The assistant has used up what its AI provider allows for one day. Please come back tomorrow.",
    "busy": "The assistant is busy or has reached its usage limit. Please try again in a few minutes.",
    "connection": "The assistant couldn't be reached. Check your connection and try again.",
    "failed": "Something went wrong while writing the answer. Please try again.",
    "request": "Something went wrong while writing the answer. Please try again.",
}
# Worth asking another model. A refused key, an empty account or a bad request would fail there too.
_ANOTHER_MODEL_MAY_WORK = {"model", "busy", "used_up", "connection", "failed"}


PAUSES = (1, 4)  # seconds before each new try when the provider breaks down
PATIENCE = 35  # seconds one call may wait for a limit on requests per minute to pass


class LLMError(Exception):
    """Something went wrong with the model. str(error) is written for visitors."""


class BrokenOff(LLMError):
    """The reply stopped halfway, after some of it had been passed on. Worth asking for again."""


class LLM:
    """Safe to share between visitors."""

    def __init__(self, settings: Settings, client: openai.OpenAI | None = None, patience: float = PATIENCE):
        if not settings.api_key and client is None:
            raise LLMError("The assistant isn't set up yet: its API key is missing.")
        if not settings.model:
            raise LLMError("The assistant isn't set up yet: LLM_MODEL has to name a model.")
        self.settings = settings
        self.patience = patience
        self.client = client or openai.OpenAI(
            api_key=settings.api_key, base_url=settings.base_url, timeout=120, max_retries=2
        )
        self._wire = ResponsesWire() if settings.api == "responses" else ChatWire()

    def stream(
        self,
        system: str,
        conversation: Sequence[LogItem],
        trace: Trace,
        tools: Sequence[ToolSpec] = (),
        use_tools: bool = True,
        cache_key: str | None = None,
    ) -> Stream:
        """Yield the text as it is written, then return the whole reply with any tool calls."""
        request = Request(
            model=self.settings.model,
            system=system,
            log=conversation,
            tools=tools,
            use_tools=use_tools,
            effort=self.settings.effort,
            cache_key=cache_key,
        )
        return (yield from self._run(request, trace, "write"))

    def parse(
        self, system: str, conversation: Sequence[LogItem], shape: type[Shape], trace: Trace, fast: bool = True
    ) -> Shape:
        """Ask for data of a given shape. If it doesn't fit, say what was wrong and ask once more."""
        request = Request(
            model=self.settings.fast_model if fast else self.settings.model,
            system=system,
            log=conversation,
            schema=(shape.__name__.lower(), strict_schema(shape)),
            effort=self.settings.fast_effort if fast else self.settings.effort,
        )
        for attempt in range(2):
            reply = _drain(self._run(request, trace, shape.__name__.lower(), unseen=True))
            try:
                return shape.model_validate(_parse_object(reply.text))
            except ValueError as error:  # includes pydantic's ValidationError
                log.warning("model returned a bad %s (attempt %d): %s", shape.__name__, attempt + 1, _reason(error))
                correction = f"That didn't fit the schema: {_reason(error)}. Reply again with only the JSON object."
                retry = [*conversation, reply, {"role": "user", "content": correction}]
                request = Request(**{**vars(request), "log": retry})
        raise LLMError("The assistant couldn't make sense of that. Please try again or reword it.")

    def _run(self, request: Request, trace: Trace, name: str, unseen: bool = False) -> Stream:
        """`unseen` means that nobody reads along, so a reply that breaks off can simply start again."""
        models = list(dict.fromkeys(m for m in (request.model, self.settings.fallback_model) if m))
        waited, pauses = 0.0, list(PAUSES)
        while models:
            model, started = models.pop(0), False
            try:
                with trace.span(name, model) as span:
                    wire = self._wire.stream(self.client, Request(**{**vars(request), "model": model}))
                    while True:
                        try:
                            text = next(wire)
                        except StopIteration as done:
                            span.usage = done.value.usage
                            return done.value
                        started = True
                        yield text
            except (openai.OpenAIError, httpx2.HTTPError) as error:
                kind = _kind(error)
                started = started and not unseen
                pause = None
                if not models and not started:
                    if kind == "busy":
                        pause = _asked_to_wait(error)
                    elif kind == "failed" and pauses:
                        pause = pauses.pop(0)
                if pause is not None and waited + pause <= self.patience:
                    log.warning("%s: %s, trying again in %.0f seconds", model, kind, pause)
                    with trace.span("wait"):
                        time.sleep(pause)
                    waited += pause
                    models = [model]
                elif started and kind in ("failed", "connection"):
                    log.warning("%s: the reply broke off", model)
                    raise BrokenOff(_MESSAGES[kind]) from error
                elif started or not models or kind not in _ANOTHER_MODEL_MAY_WORK:
                    log.error("%s: model call failed (%s)", model, kind)
                    raise LLMError(_MESSAGES[kind]) from error
                else:
                    log.warning("%s: model call failed (%s), trying %s", model, kind, models[0])
        raise AssertionError("unreachable")


def _drain(stream: Stream) -> Reply:
    while True:
        try:
            next(stream)
        except StopIteration as done:
            return done.value


def strict_schema(shape: type[BaseModel]) -> dict:
    """A JSON schema that strict structured output accepts: every key required, nothing extra."""

    def tidy(node):
        if isinstance(node, list):
            return [tidy(item) for item in node]
        if not isinstance(node, dict):
            return node
        node = {k: tidy(v) for k, v in node.items() if k not in ("default", "title") or isinstance(v, dict)}
        if "properties" in node:
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
        return node

    return tidy(shape.model_json_schema())


def _parse_object(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _reason(error: ValueError) -> str:
    if isinstance(error, ValidationError):
        first = error.errors()[0]
        return f"{'.'.join(map(str, first['loc']))}: {first['msg']}"
    return "it wasn't one valid JSON object"


def _asked_to_wait(error: Exception) -> float | None:
    """How many seconds the provider wants us to wait, if it says so. Some put it only in the message."""
    if not isinstance(error, openai.APIStatusError):
        return None
    header = error.response.headers.get("retry-after", "")
    said = re.search(r"(?:retry|try again) in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", what_it_said(error))
    if re.fullmatch(r"\d+(\.\d+)?", header):
        return float(header) + 1
    return 3600 * int(said[1] or 0) + 60 * int(said[2] or 0) + float(said[3]) + 1 if said else None


def _kind(error: Exception) -> str:
    """What went wrong. A provider can refuse with an HTTP status or halfway through a stream."""
    codes = {getattr(error, "code", None), getattr(error, "type", None)}
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "key"
    if isinstance(error, openai.BadRequestError) and "api key" in what_it_said(error).lower():  # Google
        return "key"
    if "insufficient_quota" in codes:
        return "credit"
    if isinstance(error, openai.NotFoundError):
        return "model"
    if isinstance(error, openai.RateLimitError) or "rate_limit_exceeded" in codes:
        return "used_up" if (_asked_to_wait(error) or 0) > 3600 else "busy"
    if isinstance(error, (openai.APIConnectionError, httpx2.HTTPError)):  # includes timeouts
        return "connection"
    if isinstance(error, openai.APIStatusError) and not isinstance(error, openai.InternalServerError):
        return "request"
    return "failed"
