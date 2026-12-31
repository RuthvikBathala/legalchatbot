"""What the assistant can do while it researches. Everything here only reads.

A tool never raises: whatever goes wrong comes back as text that tells the model how to
put it right, because the model is the one who can.
"""

from __future__ import annotations

import calendar
import json
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src.library.search import HOUSEKEEPING, Library, Passage
from src.library.sources import Source

from .evidence import GAP, Deadline, Exhibit, Ledger, show
from .llm import strict_schema
from .wires import ToolCall, ToolSpec

RESULTS = 6
EXCERPT = (
    "\n(Only part of the section. Open it with read_section before you rest an answer on it or say what it lacks.)"
)
PART_CHARS = 6000  # one part of a long section
_TIME_LIMIT = re.compile(
    r"\b(?:within|(?:not|no) later than|before the end of|expir\w+ of|after)\b"
    r"[^.;]{0,60}\b(?:days?|weeks?|months?|years?)\b"
    r"|\b(?:days|weeks|months|years) (?:from|after|beginning|starting)\b",
    re.IGNORECASE,
)
_WAY_TO_ACT = re.compile(
    r"\b(?:complain\w*|claims?|appeals?|appl(?:y|ication)|proceedings?|actions?|charge)\b", re.IGNORECASE
)
_EXCLUSION = re.compile(r"\b(?:do|does|shall) not (?:apply|extend)\b|\bexempt", re.IGNORECASE)
_COUNT = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
NUMBERS = {word: n for n, word in enumerate(_COUNT, start=1)} | {
    "fourteen": 14,
    "fifteen": 15,
    "twenty-one": 21,
    "twenty-eight": 28,
    "thirty": 30,
    "sixty": 60,
    "ninety": 90,
}


class SearchLaw(BaseModel):
    """Search the law library. Write the query as a statute would put it, not as people talk: "deductions from
    wages", not "boss took my money". One idea per query. Returns the best matching passages, not whole sections."""

    query: str = Field(description="A short phrase in the wording of a statute.")
    law: str | None = Field(description="Search only this law, or null for all of them.")


class ReadSection(BaseModel):
    """Open a whole section, in parts if it is long. Also lists the sections it refers to and the sections that
    mention it, which is often where exceptions, qualifying periods, time limits and penalties are."""

    law: str = Field(description="The law the section is in.")
    section: str = Field(description='The number alone, such as "13", "80F", "Schedule 2" or "1030".')
    part: int = Field(description="1, unless you were told there are more parts.")


class FindDefinition(BaseModel):
    """Find where the law says what a word means. Use it when the outcome turns on whether something counts as,
    for example, an "employee", a "consumer" or a "dwelling"."""

    term: str = Field(description="The word or short phrase.")
    law: str | None = Field(description="Look only in this law, or null for all of them.")


class CalculateDeadline(BaseModel):
    """Add a time limit to a date. Always use this for dates instead of working them out yourself, and read the
    section that sets the limit first, because its wording decides which day is the last."""

    start_date: str = Field(description="The day the time starts to run, as YYYY-MM-DD.")
    amount: int
    unit: Literal["days", "weeks", "months", "years"]
    first_day_counts: bool = Field(
        description='true if the law says "beginning with" or "beginning on" that day, false if it says "after", '
        '"from" or "of" it.'
    )


TOOLS: dict[str, type[BaseModel]] = {
    "search_law": SearchLaw,
    "read_section": ReadSection,
    "find_definition": FindDefinition,
    "calculate_deadline": CalculateDeadline,
}


@dataclass(frozen=True)
class ToolResult:
    text: str  # for the model
    label: str  # for the person watching
    ok: bool = True


class Toolbox:
    """The tools for one reply. What they find goes into the conversation's ledger."""

    def __init__(self, library: Library, ledger: Ledger, today: date | None = None):
        self.library = library
        self.ledger = ledger
        self.today = today or date.today()
        self._done: set[str] = set()
        self.shown: set[tuple[str, int]] = set()  # passages the model has in front of it now

    def specs(self) -> list[ToolSpec]:
        names = [source.short for source in self.library.country.sources]
        specs = []
        for name, shape in TOOLS.items():
            schema = strict_schema(shape)
            description = re.sub(r"\s+", " ", schema.pop("description"))
            if law := schema["properties"].get("law"):
                choices = {"type": "string", "enum": names}
                nullable = "anyOf" in law
                schema["properties"]["law"] = {
                    "description": law["description"],
                    **({"anyOf": [choices, {"type": "null"}]} if nullable else choices),
                }
            specs.append(ToolSpec(name, description, schema))
        return specs

    def run(self, call: ToolCall) -> ToolResult:
        shape = TOOLS.get(call.name)
        if shape is None:
            return ToolResult(f"There is no tool called {call.name}. Use: {', '.join(TOOLS)}.", "", ok=False)
        try:
            raw = json.loads(call.arguments or "{}")
            # Services that don't enforce the schema let models leave out what doesn't matter.
            given = {"law": None, "part": 1, "first_day_counts": False, **raw} if isinstance(raw, dict) else raw
            wanted = shape.model_validate(given)
        except ValidationError as error:
            wrong = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            return ToolResult(f"Those arguments don't work. {wrong}. Correct them and try again.", "", ok=False)
        except ValueError:
            return ToolResult("The arguments weren't valid JSON. Try again.", "", ok=False)
        once = f"{call.name} {wanted.model_dump_json()}"
        if once in self._done:
            return ToolResult("You already made this exact call, and its result is above. Do something else.", "")
        self._done.add(once)
        return getattr(self, f"_{call.name}")(wanted)

    # The tools --------------------------------------------------------------

    def _search_law(self, wanted: SearchLaw) -> ToolResult:
        source, problem = self._law(wanted.law)
        if problem:
            return problem
        found = self.library.search([wanted.query], limit=RESULTS, source=source)
        label = f"Searched {source.short if source else 'the library'} for “{wanted.query}”"
        if not found:
            return ToolResult("Nothing matches. Try other statutory wording, or the library may not cover this.", label)
        return ToolResult(self.present(found), label)

    def _read_section(self, wanted: ReadSection) -> ToolResult:
        source, problem = self._law(wanted.law)
        if problem or source is None:
            return problem or ToolResult("Say which law.", "", ok=False)
        section = self.library.section(source, wanted.section)
        if section is None:
            return ToolResult(
                f"{source.short} has no section “{wanted.section}” in this library. Search for it by subject.",
                "",
                ok=False,
            )
        parts = _parts(section.passages)
        if not 1 <= wanted.part <= len(parts):
            return ToolResult(f"{section.label} has {len(parts)} part(s).", "", ok=False)
        chosen = parts[wanted.part - 1]
        for passage in chosen:
            exhibit = self.ledger.add(passage)
            self.shown.add((source.id, passage.id))
        text = show(exhibit, "\n".join(passage.text for passage in chosen))
        if len(parts) > 1:
            text += f"\n\nThis is part {wanted.part} of {len(parts)}."
        for title, linked in (
            ("Mentioned in", self.library.pointed_at_by(section)),
            ("Refers to", self.library.points_to(section)),
        ):
            if linked:
                rows = "\n".join(f"- {law.label(number)}: {heading}" for law, number, heading in linked)
                text += f"\n\n{title}:\n{rows}"
        return ToolResult(text, f"Read {section.label}")

    def _find_definition(self, wanted: FindDefinition) -> ToolResult:
        source, problem = self._law(wanted.law)
        if problem:
            return problem
        found = self.library.definitions(wanted.term, source)
        label = f"Looked up what “{wanted.term}” means"
        if not found:
            return ToolResult("No definition found. The word may have its ordinary meaning, or try a search.", label)
        return ToolResult(self.present(found), label)

    def _calculate_deadline(self, wanted: CalculateDeadline) -> ToolResult:
        try:
            start = date.fromisoformat(wanted.start_date)
            end = _add(start, wanted.amount, wanted.unit)
        except (ValueError, OverflowError):
            return ToolResult("That isn't a date this can work with. Use YYYY-MM-DD.", "", ok=False)
        why, law = "", self._sets_limit(wanted.amount, wanted.unit)
        first_day_counts = wanted.first_day_counts
        # One day can decide a case, so the section's own words settle this, not the model.
        if begins := self._sets_limit(wanted.amount, wanted.unit, r"\W+(?:beginning|starting)\s+(?:with|on)\b"):
            first_day_counts, why = (
                True,
                f" The first day counts, because {begins} says the period begins with that day.",
            )
        if first_day_counts:
            # A period that begins with the 5th ends on the 4th. One that begins with 31 August and would
            # end on 31 February has already been cut to the last day of the month, so it stays there.
            if wanted.unit in ("days", "weeks") or end.day == start.day:
                end -= timedelta(days=1)
            why = why or " The first day counts."
        away = (end - self.today).days
        when = "today" if away == 0 else f"{away} days from now" if away > 0 else f"{-away} days ago"
        result = (
            f"{wanted.amount} {wanted.unit} from {day_name(start)}: the last day is {day_name(end)} ({when}).{why} "
            "Weekends, holidays and extensions are not considered."
        )
        if not law:
            result += (
                f" But no section you have read sets a limit of {wanted.amount} {wanted.unit}. Read the one that does, "
                "or don't use this date."
            )
        self.ledger.dates.append(Deadline(result, end, wanted.amount, wanted.unit, law))
        return ToolResult(
            result,
            f"Worked out {wanted.amount} {wanted.unit} from {day_name(start)}",
        )

    # Helpers ----------------------------------------------------------------

    def _sets_limit(self, amount: int, unit: str, then: str = "") -> str:
        """The section read so far that speaks of a time this long, such as "six months"."""
        number = "|".join([str(amount), *(word for word, value in NUMBERS.items() if value == amount)])
        if amount == 1:
            number += "|an?"
        limit = re.compile(rf"\b(?:{number})[\s-]+(?:\w+\s+)?{unit[:-1]}s?\b{then}", re.IGNORECASE)
        return next((e.label for e in self.ledger if limit.search(f"{e.text}\n{e.update}")), "")

    def present(self, passages: list[Passage]) -> str:
        """Add passages to the ledger and lay them out, without repeating text already shown."""
        fresh: dict[int, list[str]] = {}
        partial: set[int] = set()
        for passage in passages:
            exhibit = self.ledger.add(passage)
            fresh.setdefault(exhibit.n, [])
            if (passage.source.id, passage.id) not in self.shown:
                self.shown.add((passage.source.id, passage.id))
                fresh[exhibit.n].append(passage.text)
        for n in fresh:  # a heading such as "Judicial review" can hide the very rule that is needed
            exhibit = self.ledger[n]
            if len(exhibit.parts) < len(self.library.section(exhibit.source, exhibit.number).passages):
                partial.add(n)
        return "\n\n".join(
            show(self.ledger[n], GAP.join(texts) if texts else "(text already shown above)")
            + (EXCERPT if n in partial else "")
            for n, texts in fresh.items()
        )

    def related(self, passages: list[Passage], sections: int = 3, each: int = 8) -> str:
        """Sections that mention the best results and aren't in the ledger yet, by heading only. The ones that
        set a time limit or an exclusion come first and say so: those are what an answer can't do without."""
        top = list(dict.fromkeys((p.source, p.number) for p in passages))[:sections]
        rows: dict[str, str] = {}
        for source, number in top:
            linked = []
            for law, other, heading in self.library.pointed_at_by(self.library.section(source, number), limit=30):
                if not self.ledger.find(law, other) and not HOUSEKEEPING.search(heading):
                    linked.append((_what_it_limits(self.library.section(law, other).text), law, other, heading))
            linked.sort(key=lambda row: not row[0])
            for limits, law, other, heading in linked[:each]:
                notes = "; ".join([f"mentions [{self.ledger.find(source, number).n}]", *limits])
                rows.setdefault(law.label(other), f": {heading} ({notes})")
        return "\n".join(f"- {label}{rest}" for label, rest in rows.items())

    def time_limits(self, cited: set[int], limit: int = 6) -> list[str]:
        """Sections linked to the cited ones, either way round, that set a time limit on doing something about
        it. Those already read count too: a model can read a deadline and still say that there is none."""
        rows: dict[str, bool] = {}
        for exhibit in [self.ledger[n] for n in sorted(cited) if n <= len(self.ledger)]:
            section = self.library.section(exhibit.source, exhibit.number)
            linked = [*self.library.points_to(section, limit=30), *self.library.pointed_at_by(section, limit=30)]
            for law, number, heading in [(exhibit.source, exhibit.number, exhibit.heading), *linked]:
                text = self.library.section(law, number).text
                if not HOUSEKEEPING.search(heading) and _TIME_LIMIT.search(text) and _WAY_TO_ACT.search(text):
                    acts = bool(_WAY_TO_ACT.search(heading))
                    rows[f"{law.label(number)}: {heading}"] = acts
        return sorted(rows, key=lambda row: not rows[row])[:limit]

    def recall(self, exhibits: list[Exhibit]) -> str:
        """Lay out law found earlier in the conversation."""
        for exhibit in exhibits:
            self.shown.update((exhibit.source.id, passage_id) for passage_id in exhibit.parts)
        return "\n\n".join(show(exhibit) for exhibit in exhibits)

    def _law(self, name: str | None) -> tuple[Source | None, ToolResult | None]:
        if not name:
            return None, None
        source = self.library.find_source(name)
        if source:
            return source, None
        names = ", ".join(s.short for s in self.library.country.sources)
        return None, ToolResult(f"The library doesn't hold “{name}”. It holds: {names}.", "", ok=False)


def _what_it_limits(text: str) -> list[str]:
    kinds = {"SETS A TIME LIMIT": _TIME_LIMIT, "SAYS WHAT IS LEFT OUT": _EXCLUSION}
    return [name for name, pattern in kinds.items() if pattern.search(text)]


def _parts(passages: tuple[Passage, ...]) -> list[list[Passage]]:
    parts: list[list[Passage]] = [[]]
    for passage in passages:
        if parts[-1] and sum(len(p.text) for p in parts[-1]) + len(passage.text) > PART_CHARS:
            parts.append([])
        parts[-1].append(passage)
    return parts


def _add(start: date, amount: int, unit: str) -> date:
    if unit in ("days", "weeks"):
        return start + timedelta(**{unit: amount})
    months = start.month - 1 + amount * (12 if unit == "years" else 1)
    year, month = start.year + months // 12, months % 12 + 1
    return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


def day_name(day: date) -> str:
    return f"{day:%A} {day.day} {day:%B %Y}"
