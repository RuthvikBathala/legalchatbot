"""What each answer took: steps, time and tokens. Never what anyone typed.

If OpenTelemetry is installed, the same spans are sent there too, named after its
conventions for generative AI. Nothing else is needed than to run the app under
`opentelemetry-instrument`.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

try:
    from opentelemetry import trace as otel
except ImportError:  # optional
    otel = None


@dataclass(frozen=True)
class Usage:
    input: int = 0
    cached: int = 0  # part of input, billed at a discount
    output: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(self.input + other.input, self.cached + other.cached, self.output + other.output)


@dataclass
class Span:
    name: str
    model: str = ""
    seconds: float = 0.0
    usage: Usage = field(default_factory=Usage)
    error: str = ""


class Trace:
    """The record of one reply."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._started = time.monotonic()
        self._ended: float | None = None
        self._tracer = otel.get_tracer("legalchatbot") if otel else None
        self._root = self._tracer.start_span("invoke_agent legalchatbot") if otel else None

    @contextmanager
    def span(self, name: str, model: str = "") -> Iterator[Span]:
        span, started = Span(name, model), time.monotonic()
        self.spans.append(span)
        # Attached to the root by hand: the reply is a generator, so the "current" span
        # could change under us between two pieces of text.
        twin = self._tracer.start_span(name, context=otel.set_span_in_context(self._root)) if otel else None
        try:
            yield span
        except Exception as error:
            span.error = type(error).__name__
            raise
        finally:
            span.seconds = time.monotonic() - started
            if twin:
                twin.set_attribute("gen_ai.operation.name", "chat" if model else "execute_tool")
                if span.model:
                    twin.set_attribute("gen_ai.request.model", span.model)
                    twin.set_attribute("gen_ai.usage.input_tokens", span.usage.input)
                    twin.set_attribute("gen_ai.usage.output_tokens", span.usage.output)
                if span.error:
                    twin.set_attribute("error.type", span.error)
                twin.end()

    def close(self) -> None:
        self._ended = time.monotonic()
        if self._root:
            self._root.end()

    @property
    def usage(self) -> Usage:
        return sum((span.usage for span in self.spans), Usage())

    @property
    def seconds(self) -> float:
        return (self._ended or time.monotonic()) - self._started

    def summary(self) -> str:
        used = self.usage
        calls = sum(bool(span.model) for span in self.spans)
        return (
            f"seconds={self.seconds:.1f} model_calls={calls} tool_calls={len(self.spans) - calls} "
            f"input_tokens={used.input} cached_tokens={used.cached} output_tokens={used.output}"
        )
