"""The assistant: reads the question, researches the law, writes an answer and checks it.

    read      one quick model call: facts, area of law, search phrases, what is missing
    research  the model works with the tools in tools.py until it can answer
    write     the same model call that decides it is done writes the answer
    check     verify.py goes through it statement by statement

`reply` is a generator of events, so any front end can show what is happening. The
assistant keeps nothing between replies: the caller holds the conversation and its ledger.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from datetime import date

from src.library.search import Library, Passage

from .citations import CheckedAnswer, check_answer
from .evidence import Exhibit, Ledger
from .intake import DOMAINS, Intake, run_intake
from .llm import LLM, LLMError
from .prompts import load
from .safety import help_message, spot_urgency
from .tools import TOOLS, Toolbox, ToolResult
from .tracing import Trace
from .verify import Review, review
from .wires import LogItem, Message, Reply, ToolOutput

log = logging.getLogger("legalchatbot")

# The bounds on one reply, whatever the model decides to do.
MAX_CALLS_AT_ONCE = 6
MAX_INPUT_TOKENS = 120_000
MAX_SECONDS = 120
MAX_RECALLED_CHARS = 12_000

WRAP_UP = "That is all the research there is room for. Write the answer now from the sources you have."


# Events -------------------------------------------------------------------------


@dataclass(frozen=True)
class Help:
    """Someone may be at risk. Comes first and doesn't depend on the model."""

    text: str


@dataclass(frozen=True)
class Step:
    """What the assistant is doing, for the person waiting."""

    text: str


@dataclass(frozen=True)
class Draft:
    """The next piece of the answer as it is written, before it has been checked."""

    text: str


@dataclass(frozen=True)
class Discard:
    """The draft so far was not the answer. Clear it."""


@dataclass(frozen=True)
class NotLegal:
    """There was nothing legal to answer."""


@dataclass(frozen=True)
class Questions:
    """The assistant would like to know more before it answers."""

    questions: tuple[str, ...]


@dataclass(frozen=True)
class Answer:
    """The finished answer, after every check."""

    text: str
    checked: CheckedAnswer
    review: Review
    exhibits: tuple[Exhibit, ...]  # the sources it cites
    trace: Trace


Event = Help | Step | Draft | Discard | NotLegal | Questions | Answer


# The assistant --------------------------------------------------------------------


class Assistant:
    def __init__(self, llm: LLM, library: Library, max_steps: int = 6, today: date | None = None):
        self.llm = llm
        self.library = library
        self.country = library.country
        self.max_steps = max_steps
        self.today = today

    def reply(
        self, conversation: list[Message], ledger: Ledger, follow_up: bool = False, may_ask: bool = True
    ) -> Iterator[Event]:
        """`conversation` ends with the person's latest message. `may_ask` allows questions back."""
        trace = Trace()
        try:
            yield from self._reply(conversation, ledger, follow_up, may_ask, trace)
        finally:
            trace.close()
            log.info("reply country=%s %s", self.country.code, trace.summary())

    def _reply(
        self, conversation: list[Message], ledger: Ledger, follow_up: bool, may_ask: bool, trace: Trace
    ) -> Iterator[Event]:
        latest = next(m["content"] for m in reversed(conversation) if m["role"] == "user")
        helped = help_message(self.country.code, spot_urgency(latest))
        if helped:
            yield Help(helped)

        yield Step("Reading what you wrote")
        intake = run_intake(self.llm, self.country, conversation, trace)
        if not helped and (helped := help_message(self.country.code, intake.urgent)):
            yield Help(helped)
        if not intake.is_legal and not follow_up:
            yield NotLegal()
            return
        if may_ask and intake.follow_up_questions:
            yield Questions(tuple(intake.follow_up_questions))
            return

        toolbox = Toolbox(self.library, ledger, self.today)
        written = yield from self._research(toolbox, conversation, intake, latest, follow_up, trace)
        yield Step("Checking each statement against the law")
        reviewed = review(self.llm, written.text, ledger, trace, _background(toolbox, conversation))
        checked = check_answer(reviewed.text, ledger)
        text = "\n\n".join([*self._notes(intake, written), checked.text])
        yield Answer(text, checked, reviewed, tuple(ledger[n] for n in sorted(checked.cited)), trace)

    # Research -----------------------------------------------------------------

    def _research(
        self,
        toolbox: Toolbox,
        conversation: list[Message],
        intake: Intake,
        latest: str,
        follow_up: bool,
        trace: Trace,
    ) -> Generator[Event, None, Reply]:
        system = load("research").format(
            country=self.country.name,
            scope=self.country.scope,
            laws="\n".join(f"- {source.short}" for source in self.country.sources),
        )
        yield Step("Looking up the law")
        briefing = self._briefing(toolbox, conversation, intake, latest, follow_up, trace)
        messages: list[LogItem] = [*conversation, {"role": "user", "content": briefing}]
        # Only ever added to, never edited, so the provider can reuse what it has already read.
        for step in range(1, self.max_steps + 1):
            spent = trace.usage.input > MAX_INPUT_TOKENS or trace.seconds > MAX_SECONDS
            last = step == self.max_steps or (spent and step > 1)
            if last and step > 1:
                messages.append({"role": "user", "content": WRAP_UP})
            reply = yield from self._write(system, messages, toolbox, trace, use_tools=not last)
            if last or not reply.tool_calls:
                break
            if reply.text:
                yield Discard()
            messages.append(reply)
            for number, call in enumerate(reply.tool_calls):
                if number < MAX_CALLS_AT_ONCE:
                    with trace.span(call.name if call.name in TOOLS else "unknown_tool"):
                        result = toolbox.run(call)
                else:  # every call needs an answer, or the provider refuses the next request
                    result = ToolResult("Too many calls at once. Ask again if you still need this.", "", ok=False)
                messages.append(ToolOutput(call.id, result.text))
                if result.label:
                    yield Step(result.label)

        if not reply.text.strip():  # rare: it stopped without a word, or kept asking for tools
            messages.append({"role": "user", "content": WRAP_UP})
            reply = yield from self._write(system, messages, toolbox, trace, use_tools=False)
        if not reply.text.strip():
            raise LLMError("The assistant returned an empty answer. Please try again.")
        return reply

    def _write(
        self, system: str, messages: list[LogItem], toolbox: Toolbox, trace: Trace, use_tools: bool
    ) -> Generator[Event, None, Reply]:
        stream = self.llm.stream(
            system,
            messages,
            trace,
            tools=toolbox.specs(),
            use_tools=use_tools,
            cache_key=f"legalchatbot-{self.country.code}",
        )
        while True:
            try:
                yield Draft(next(stream))
            except StopIteration as done:
                return done.value

    def _briefing(
        self,
        toolbox: Toolbox,
        conversation: list[Message],
        intake: Intake,
        latest: str,
        follow_up: bool,
        trace: Trace,
    ) -> str:
        """What the model starts from: the facts, the first search, and how to answer."""
        ledger = toolbox.ledger
        parts = [_today(toolbox), f"SITUATION\n{_situation(intake)}"]
        if follow_up and len(ledger):
            cited = _cited_before(conversation, ledger)
            if cited:
                parts.append(f"SOURCES YOU CITED EARLIER\n\n{toolbox.recall(cited)}")
        with trace.span("first_search"):
            found = self._first_search(intake, latest)
            shown = toolbox.present(found)
            related = toolbox.related(found)
        if found:
            parts.append(f"SOURCES FOUND BY THE FIRST SEARCH\n\n{shown}")
            if related:
                parts.append(f"SECTIONS THAT MENTION THEM (not opened yet)\n{related}")
        else:
            parts.append(
                "SOURCES FOUND BY THE FIRST SEARCH\n\nNone. If your own searches find nothing, rule 4 applies."
            )
        parts.append(f"HOW TO ANSWER\n{load('follow_up' if follow_up else 'first_answer')}")
        return "\n\n".join(parts)

    def _first_search(self, intake: Intake, latest: str) -> list[Passage]:
        # The model's questions are often vague ("Is this an offence?") and would crowd out the right Act.
        if queries := intake.search_queries or intake.legal_questions:
            return self.library.search(queries, topics=intake.domains)
        return self.library.search([latest[:300]], topics=intake.domains, own_words=True)

    def _notes(self, intake: Intake, written: Reply) -> list[str]:
        """What the reader must know before the answer, decided by code, not the model."""
        notes = []
        country = self.country
        if intake.other_country and intake.other_country.lower() not in country.name.lower():
            notes.append(
                f"You mentioned {intake.other_country}, but this answer uses {country.demonym} law. "
                "Use Start over to change country."
            )
        if intake.domains and not country.covering(intake.domains):
            areas = " or ".join(DOMAINS[d].lower() for d in intake.domains)
            notes.append(f"The library has no {country.demonym} law on {areas} yet, so this can only be general.")
        if written.truncated:
            notes.append("This answer was cut short because it ran too long. Ask a follow-up for the rest.")
        return notes


def _today(toolbox: Toolbox) -> str:
    today = toolbox.today
    return f"TODAY: {today:%A} {today.day} {today:%B %Y}"


def _background(toolbox: Toolbox, conversation: list[Message]) -> str:
    """What the checker needs besides the law, so that it can catch a wrong fact or date too."""
    said = "\n".join(m["content"] for m in conversation if m["role"] == "user")
    parts = [_today(toolbox), f"WHAT THE PERSON SAID\n{said}"]
    if toolbox.ledger.dates:
        parts.append("DATES WORKED OUT\n" + "\n".join(toolbox.ledger.dates))
    return "\n\n".join(parts)


def _situation(intake: Intake) -> str:
    lines = [f"Summary: {intake.summary}"]
    if intake.region:
        lines.append(f"Place: {intake.region}")
    if intake.facts:
        lines.append("Facts given:\n" + "\n".join(f"- {fact}" for fact in intake.facts))
    if intake.legal_questions:
        lines.append("Questions to settle:\n" + "\n".join(f"- {question}" for question in intake.legal_questions))
    return "\n".join(lines)


def _cited_before(conversation: list[Message], ledger: Ledger) -> list[Exhibit]:
    """The sources earlier answers relied on, newest answer first, up to a limit."""
    chosen: dict[int, Exhibit] = {}
    room = MAX_RECALLED_CHARS
    for message in reversed(conversation):
        if message["role"] == "assistant":
            for n in map(int, re.findall(r"\[(\d{1,3})\]", message["content"])):
                if 1 <= n <= len(ledger) and n not in chosen and len(ledger[n].text) <= room:
                    chosen[n] = ledger[n]
                    room -= len(ledger[n].text)
    return [chosen[n] for n in sorted(chosen)]
