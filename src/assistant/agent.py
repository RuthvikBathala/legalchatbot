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

from src.library.references import named_by
from src.library.search import MIN_BEST, Library, Passage

from .citations import CheckedAnswer, check_answer
from .evidence import Exhibit, Ledger
from .intake import DOMAINS, Intake, run_intake
from .llm import LLM, BrokenOff, LLMError
from .prompts import load
from .safety import help_message, spot_urgency
from .tools import PART_CHARS, TOOLS, Toolbox, ToolResult, day_name
from .tracing import Trace
from .verify import Background, Review, date_problem, never_say_no_deadline, no_deadline_found, review
from .wires import LogItem, Message, Reply, ToolOutput

log = logging.getLogger("legalchatbot")

# The bounds on one reply, whatever the model decides to do.
MAX_CALLS_AT_ONCE = 6
LIMITS_EACH = 2  # sections added to the first search for each phrase about exclusions and time limits
MAX_INPUT_TOKENS = 120_000
MAX_SECONDS = 120
MAX_RECALLED_CHARS = 12_000
MAX_COMPLETED_CHARS = 12_000  # law added to the first search to show short sections whole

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
        missing = self._missing_sections(latest)
        written = yield from self._research(toolbox, conversation, intake, latest, follow_up, missing, trace)
        yield Step("Checking each statement against the law")
        said = "\n".join(m["content"] for m in conversation if m["role"] == "user")
        background = Background(day_name(toolbox.today), said, tuple(ledger.dates), tuple(missing))
        reviewed = review(self.llm, _from_the_top(written.text), ledger, trace, background)
        told = " ".join([self.country.scope, *missing])
        checked = check_answer(never_say_no_deadline(reviewed.text), ledger, told=told)
        text = "\n\n".join([*missing, *self._notes(intake, written), checked.text])
        yield Answer(text, checked, reviewed, tuple(ledger[n] for n in sorted(checked.cited)), trace)

    # Research -----------------------------------------------------------------

    def _research(
        self,
        toolbox: Toolbox,
        conversation: list[Message],
        intake: Intake,
        latest: str,
        follow_up: bool,
        missing: list[str],
        trace: Trace,
    ) -> Generator[Event, None, Reply]:
        system = load("research").format(
            country=self.country.name,
            scope=self.country.scope,
            laws="\n".join(f"- {source.short}" for source in self.country.sources),
        )
        yield Step("Looking up the law")
        briefing = self._briefing(toolbox, conversation, intake, latest, follow_up, missing, trace)
        messages: list[LogItem] = [*conversation, {"role": "user", "content": briefing}]
        said = "\n".join(m["content"] for m in conversation if m["role"] == "user")

        def facts() -> tuple[Ledger, Background]:
            return toolbox.ledger, Background(day_name(toolbox.today), said, tuple(toolbox.ledger.dates))

        # Each check may send the answer back once. The review at the end marks what is still wrong.
        checks = [
            ("Working out the dates", lambda text: date_problem(text, *facts())),
            ("Looking for a deadline", lambda text: _missed_deadline(text, toolbox)),
        ]

        # Only ever added to, never edited, so the provider can reuse what it has already read.
        for step in range(1, self.max_steps + 1):
            spent = trace.usage.input > MAX_INPUT_TOKENS or trace.seconds > MAX_SECONDS
            last = step == self.max_steps or (spent and step > 1)
            if last and step > 1:
                messages.append({"role": "user", "content": WRAP_UP})
            reply = yield from self._write(system, messages, toolbox, trace, use_tools=not last)
            if not last and not reply.tool_calls:
                failed = next(((c, problem) for c in checks if (problem := c[1](reply.text))), None)
                if failed:
                    checks.remove(failed[0])
                    yield Discard()
                    yield Step(failed[0][0])
                    messages += [reply, {"role": "user", "content": failed[1]}]
                    continue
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
        for tries_left in (2, 1, 0):
            stream = self.llm.stream(
                system,
                messages,
                trace,
                tools=toolbox.specs(),
                use_tools=use_tools,
                cache_key=f"legalchatbot-{self.country.code}",
            )
            try:
                while True:
                    yield Draft(next(stream))
            except StopIteration as done:
                return done.value
            except BrokenOff:  # half an answer could be missing the exception or the deadline
                if not tries_left:
                    raise
                yield Discard()
        raise AssertionError("unreachable")

    def _briefing(
        self,
        toolbox: Toolbox,
        conversation: list[Message],
        intake: Intake,
        latest: str,
        follow_up: bool,
        missing: list[str],
        trace: Trace,
    ) -> str:
        """What the model starts from: the facts, the first search, and how to answer."""
        ledger = toolbox.ledger
        parts = [f"TODAY: {day_name(toolbox.today)}", f"SITUATION\n{_situation(intake)}"]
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
        if missing:
            parts.append("ALREADY TOLD TO THE PERSON\n" + "\n".join(missing))
        parts.append(f"HOW TO ANSWER\n{load('follow_up' if follow_up else 'first_answer')}")
        return "\n\n".join(parts)

    def _first_search(self, intake: Intake, latest: str) -> list[Passage]:
        # The model's questions are often vague ("Is this an offence?") and would crowd out the right Act.
        if queries := intake.search_queries or intake.legal_questions:
            found = self.library.search(queries, topics=intake.domains)
            return self._in_full([*found, *self._limits(intake.limit_queries, found)])
        return self.library.search([latest[:300]], topics=intake.domains, own_words=True)

    def _in_full(self, found: list[Passage]) -> list[Passage]:
        """Short sections whole, best first, while there is room. A right and the time limit on it are often
        in different subsections, and a model that has seen one of them doesn't always look for the other."""
        room, complete = MAX_COMPLETED_CHARS, []
        for source, number in dict.fromkeys((p.source, p.number) for p in found):
            excerpts = [p for p in found if (p.source, p.number) == (source, number)]
            whole = self.library.section(source, number).passages
            size = sum(len(p.text) for p in whole)
            more = size - sum(len(p.text) for p in excerpts)
            if size <= PART_CHARS and more <= room:
                room -= more
                complete += whole
            else:
                complete += excerpts
        return complete

    def _limits(self, queries: list[str], found: list[Passage]) -> list[Passage]:
        """What could take the right away, looked for in the law that fits best. On its own, a phrase
        such as "does not apply to managers" would match any law."""
        if not found:
            return []
        have = {(p.source.id, p.number) for p in found}
        extra: list[Passage] = []
        for query in queries:
            fresh = [
                p
                for p in self.library.search([query], source=found[0].source, limit=6)
                if (p.source.id, p.number) not in have and p.similarity >= MIN_BEST
            ][:LIMITS_EACH]
            have |= {(p.source.id, p.number) for p in fresh}
            extra += fresh
        return extra

    def _missing_sections(self, latest: str) -> list[str]:
        """Sections the person names that don't exist in our copy. Code can be sure of that. A model asked
        about "section 999" may talk around it."""
        notes = []
        for source, number in named_by(latest, self.country.sources):
            if self.library.section(source, number) is None:
                place = source.label(number).removeprefix(source.short).strip(" ,")
                notes.append(
                    f"The library's copy of {source.short} has no {place}. "
                    "Check that number with whoever gave it to you."
                )
        return notes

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


def _missed_deadline(answer: str, toolbox: Toolbox) -> str:
    """Code follows the links between sections, so "no deadline" is never said without a look."""
    cited = no_deadline_found(answer)
    if not cited:
        return ""
    if not (rows := toolbox.time_limits(cited)):
        return (
            "Your answer says that no deadline was found. Search the law you cite once more for one: the time limit "
            "for making the complaint, claim or appeal that this person would make. Then write the whole answer again."
        )
    return (
        "Your answer says that no deadline was found. These sections are linked to the ones you cite and set a time "
        "limit:\n" + "\n".join(f"- {row}" for row in rows) + "\nOpen the ones that could limit what this person can "
        "do and that you haven't read in full. If none does, search this law once for the time limit. Then write the "
        "whole answer again, with the time limit if one applies."
    )


def _from_the_top(answer: str) -> str:
    """Without what a model may say to itself before a first answer, which starts with a heading."""
    return answer[max(0, answer.find("### Short answer")) :]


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
