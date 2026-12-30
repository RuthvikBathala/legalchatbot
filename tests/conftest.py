from __future__ import annotations

import json

import pytest

from src.library.sources import countries
from src.pipeline.retriever import Library, Passage


@pytest.fixture(scope="session")
def uk_library() -> Library:
    return Library(countries()["uk"])


def make_passage(number: str = "2", text: str = "A person is in breach of this section if", **changes) -> Passage:
    source = countries()["uk"].source(changes.pop("source_id", "fraud_act_2006"))
    values = {"heading": "Fraud by false representation", "page": 2, "similarity": 0.9} | changes
    return Passage(source=source, number=number, text=text, **values)


class FakeLLM:
    """Stands in for the model. Records what it was sent."""

    def __init__(self, intake: dict | None = None, answer: str = "You may have a claim [1].", error=None):
        self.intake = {
            "is_legal": True,
            "summary": "The person was tricked into sending money.",
            "domains": ["criminal_law"],
            "facts": ["They sent money."],
            "legal_questions": ["Is it fraud?"],
            "search_queries": ["fraud by false representation"],
            "follow_up_questions": [],
            "urgent": "none",
        } | (intake or {})
        self.answer = answer
        self.error = error
        self.json_calls: list = []
        self.stream_calls: list = []

    def json(self, system, messages):
        self.json_calls.append((system, messages))
        if self.error:
            raise self.error
        return json.loads(json.dumps(self.intake))

    def stream(self, system, messages):
        self.stream_calls.append((system, messages))
        yield self.answer
