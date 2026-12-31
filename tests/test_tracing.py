import pytest

from src.assistant import tracing
from src.assistant.tracing import Trace, Usage


def fill(trace: Trace) -> None:
    with trace.span("write", "big") as span:
        span.usage = Usage(100, 60, 7)
    with trace.span("search_law"):
        pass
    with pytest.raises(ValueError), trace.span("write", "big"):
        raise ValueError("secret words")
    trace.close()


def test_a_reply_adds_up():
    trace = Trace()
    fill(trace)
    assert trace.usage == Usage(100, 60, 7)
    assert "model_calls=2 tool_calls=1 input_tokens=100 cached_tokens=60 output_tokens=7" in trace.summary()
    assert trace.spans[-1].error == "ValueError"


def test_it_works_without_opentelemetry(monkeypatch):
    monkeypatch.setattr(tracing, "otel", None)
    fill(Trace())


def test_spans_reach_opentelemetry_without_content(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter, provider = InMemorySpanExporter(), sdk.TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing.otel, "get_tracer", provider.get_tracer)
    fill(Trace())
    spans = {span.name: span for span in exporter.get_finished_spans()}
    root = spans["invoke_agent legalchatbot"]
    assert spans["search_law"].parent.span_id == root.context.span_id
    assert spans["search_law"].attributes["gen_ai.operation.name"] == "execute_tool"
    assert "secret words" not in "".join(span.to_json() for span in spans.values())
