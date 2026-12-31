from __future__ import annotations

import json
import re

import pytest

from src.assistant.config import PROVIDERS
from src.assistant.evidence import Ledger
from src.assistant.tracing import Usage
from src.assistant.verify import Checks, Fixes
from src.assistant.wires import Reply, ToolCall
from src.library.search import Library, Passage
from src.library.sources import countries


@pytest.fixture(autouse=True)
def no_real_provider(monkeypatch):
    """Whatever is in this computer's environment or .env must not change a test."""
    for name in ("LLM_PROVIDER", "LLM_API", "LLM_MODEL", "LLM_PROVIDER_NAME", "OPENAI_BASE_URL"):
        monkeypatch.setenv(name, "")
    for provider in PROVIDERS.values():
        monkeypatch.setenv(provider.key, "")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr("src.assistant.llm.PAUSES", (0, 0))


@pytest.fixture(scope="session")
def uk_library() -> Library:
    return Library(countries()["uk"])


def make_passage(number: str = "2", text: str = "A person is in breach of this section if", **changes) -> Passage:
    source = countries()["uk"].source(changes.pop("source_id", "fraud_act_2006"))
    values = {"heading": "Fraud by false representation", "page": 2, "similarity": 0.9} | changes
    return Passage(source=source, number=number, text=text, **values)


def ledger_of(*passages: Passage) -> Ledger:
    ledger = Ledger()
    for passage in passages:
        ledger.add(passage)
    return ledger


def calls(*wanted: tuple[str, dict]) -> Reply:
    """A turn in which the model asks for tools."""
    return Reply(tool_calls=[ToolCall(f"c{i}", name, json.dumps(args)) for i, (name, args) in enumerate(wanted)])


def approve(request: str) -> dict:
    """What an honest checker says when every statement is right: real words from the source it cites."""
    sources, _, statements = request.partition("\n\nSTATEMENTS\n")
    sources = re.sub(r"(?m)^UPDATE: .*\n", "", sources)
    texts = {int(n): text for n, text in re.findall(r"(?ms)^\[(\d+)\] [^\n]*\n(.*?)(?=^\[\d+\] |\Z)", sources)}
    checks = []
    for number, text in re.findall(r"(?m)^(\d+)\. (.*)$", statements):
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", text) if int(n) in texts]
        if cited:
            quote = " ".join(texts[cited[0]].split()[:8])
            checks.append({"id": int(number), "verdict": "supported", "source": cited[0], "quote": quote})
        else:
            checks.append({"id": int(number), "verdict": "no_rule"})
    return {"checks": checks}


class FakeLLM:
    """Stands in for the model: plays the turns it is given and records what it was sent."""

    def __init__(self, intake=None, answer="You may have a claim [1].", turns=(), checks=(), fixes=(), error=None):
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
        self.turns = list(turns)  # what it does before (or instead of) the answer
        self.checks = list(checks)  # what the checker says, round by round. Approves everything after that.
        self.fixes = list(fixes)
        self.error = error
        self.parsed: list[tuple] = []  # (shape, system, conversation)
        self.streamed: list[dict] = []

    def parse(self, system, conversation, shape, trace, fast=True):
        self.parsed.append((shape, system, list(conversation)))
        if self.error:
            raise self.error
        if shape is Checks:
            data = self.checks.pop(0) if self.checks else approve(conversation[-1]["content"])
        elif shape is Fixes:
            data = self.fixes.pop(0) if self.fixes else {"fixes": []}
        else:
            data = self.intake
        if isinstance(data, Exception):
            raise data
        return shape.model_validate(json.loads(json.dumps(data)))

    def stream(self, system, conversation, trace, tools=(), use_tools=True, cache_key=None):
        self.streamed.append(
            {
                "system": system,
                "log": list(conversation),
                "tools": list(tools),
                "use_tools": use_tools,
                "key": cache_key,
            }
        )
        turn = self.turns.pop(0) if self.turns else Reply(self.answer)
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            turn = Reply(turn)
        with trace.span("write", "fake") as span:
            span.usage = turn.usage or Usage(10, 0, 5)
        if turn.text:
            yield turn.text
        return turn

    def asked(self, shape) -> list[str]:
        """The last message of every request for this shape."""
        return [conversation[-1]["content"] for wanted, _, conversation in self.parsed if wanted is shape]
