"""Check a finished answer, statement by statement, against the law it cites.

A second reading by the model, which sees only the statements and the sources, judges
each one and copies out the words that back it. Code then looks for those words in the
source, so a made-up quote counts for nothing. Code also has its own idea of what needs a
source: a date, a time limit or a section that the person didn't mention. What fails is
rewritten or taken out once, checked again, and marked if it still fails.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from .evidence import Deadline, Ledger, show
from .llm import LLM, LLMError
from .prompts import load
from .tools import NUMBERS
from .tracing import Trace

log = logging.getLogger("legalchatbot")

NOT_CONFIRMED = "(not confirmed)"
MIN_QUOTE_WORDS = 3
MAX_UNCITED_CHARS = 40_000

_CITES = r"\[\d{1,3}(?:\s*[,;]\s*\d{1,3})*\](?!\()"
_MARKER = re.compile(r"^\s*(?:(?:[-*+•]|\d{1,2}[.)])\s+)?")
_SENTENCE_END = re.compile(rf"[.!?:][\"”’')*_]*(?:\s*{_CITES})*(?=\s+[A-Z“\"'*_(£$€₹\d])")
_ABBREVIATION = re.compile(
    r"(?:\b(?:s|ss|sec|art|arts|no|nos|v|vs|etc|mr|mrs|ms|dr|rs|co|ltd|fed|crim|para|ch|e\.g|i\.e)|\b[A-Z])\.$",
    re.IGNORECASE,
)
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = rf"({'|'.join(_MONTHS)})[a-z]*\.?"
_DATES = re.compile(
    rf"\b(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}(?:,?\s+(?P<y1>\d{{4}}))?\b"
    rf"|\b{_MONTH}\s+(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(?P<y2>\d{{4}})\b)?",
    re.IGNORECASE,
)


# Splitting an answer into statements -------------------------------------------


@dataclass(frozen=True)
class Statement:
    id: int
    text: str
    start: int = 0
    end: int = 0

    @property
    def cites(self) -> list[int]:
        groups = re.findall(_CITES, self.text)
        return list(dict.fromkeys(int(n) for group in groups for n in re.findall(r"\d+", group)))


def split_statements(answer: str) -> list[Statement]:
    """Sentences, with where they are in the answer. Headings are left out."""
    spans: list[tuple[int, int]] = []
    for line in re.finditer(r"[^\n]+", answer):
        if re.match(r"\s*(?:#|\||-{3,})", line.group()):
            continue
        start = line.start() + _MARKER.match(line.group()).end()
        for end in _SENTENCE_END.finditer(answer, start, line.end()):
            piece = answer[start : end.end()]
            if not _ABBREVIATION.search(piece):
                if not _is_label(piece):
                    spans.append((start, end.end()))
                start = end.end() + len(answer[end.end() :]) - len(answer[end.end() :].lstrip())
        spans.append((start, line.end()))
    kept = [(a, a + len(answer[a:b].rstrip())) for a, b in spans if len(re.findall(r"\w+", answer[a:b])) >= 3]
    return [Statement(i, answer[a:b], a, b) for i, (a, b) in enumerate(kept, start=1)]


# "However, you can..." makes no sense once the sentence before it is gone.
_LINK = re.compile(
    r"\A(?:however|but|therefore|instead|also|so|furthermore|moreover|in addition),?\s+(\w)", re.IGNORECASE
)


# Nobody has read every section, so an answer can't say that there is no deadline. People act on that.
_NO_DEADLINE = re.compile(
    r"\b(?:sources?|library|laws?|acts?|sections?)\b[^.]{0,60}\b(?:do|does|did) not\b"
    r"[^.]{0,20}\b(?:set|give|state|specify|provide|contain|mention|include|impose|name|list|say)\b"
    r"[^.]{0,50}\b(?:deadlines?|time limits?)\b"
    r"|\bno (?:[\w-]+ ){0,3}(?:deadlines?|time limits?)\b[^.]{0,60}\b(?:sources?|library|laws?|acts?|sections?)\b",
    re.IGNORECASE,
)
_WHAT_WAS_READ = re.compile(r"\b(?:sources?|library)\b", re.IGNORECASE)
MAY_BE_A_DEADLINE = "No deadline turned up in the sections read for this answer. There may still be one, so ask soon."


def _says_no_deadline(statement: Statement) -> bool:
    """With a source, "this section sets no time limit" can be true. "The sources give none" never needs one."""
    text = statement.text
    return bool(_NO_DEADLINE.search(text)) and (not statement.cites or bool(_WHAT_WAS_READ.search(text)))


def no_deadline_found(answer: str) -> set[int]:
    """The sources behind an answer that says it found no deadline. Empty if it doesn't say that."""
    statements = split_statements(answer)
    if not any(_says_no_deadline(s) for s in statements):
        return set()
    return {n for s in statements for n in s.cites}


def never_say_no_deadline(answer: str) -> str:
    statements, said = split_statements(answer), False
    texts = {s.id: s.text for s in statements}
    for statement in statements:
        if _says_no_deadline(statement):
            texts[statement.id] = "" if said else MAY_BE_A_DEADLINE
            said = True
    return put_back(answer, statements, texts)


def _is_label(piece: str) -> bool:
    """A lead-in such as "**Housing Act 1988, Section 21**:", which says nothing that needs a source."""
    short = piece.rstrip("*_ ").endswith(":") and len(piece.split()) <= 12
    return short and not _PERIOD.search(piece) and not dates(piece)


def put_back(answer: str, statements: list[Statement], texts: dict[int, str]) -> str:
    """The answer with each statement's new text. An empty text removes the statement."""
    for statement in reversed(statements):
        before, text, rest = answer[: statement.start], texts[statement.id], answer[statement.end :]
        if not text:
            rest = rest.lstrip(" ")
            if re.search(r"(?:^|\n)[ \t]*(?:(?:[-*+•]|\d{1,2}[.)])[ \t]+)?$", before):  # now first in its paragraph
                rest = _LINK.sub(lambda link: link[1].upper(), rest)
        answer = before + text + rest
    if any(not text for text in texts.values()):
        answer = re.sub(r"(?m)^[ \t]*(?:[-*+•]|\d{1,2}[.)])[ \t]*$\n?", "", answer)  # an empty bullet
        answer = re.sub(r"(?m)[ \t]+$", "", answer)
        answer = re.sub(r"(?m)^#+ [^\n]*\n\s*(?=#|\Z)", "", answer)  # a heading with nothing left under it
        answer = re.sub(r"\n{3,}", "\n\n", answer)
    return answer.strip()


# What the model returns ---------------------------------------------------------


class Check(BaseModel):
    id: int
    verdict: Literal["supported", "partly", "unsupported", "no_rule"]
    source: int | None = None
    quote: str | None = None
    problem: str | None = None


class Checks(BaseModel):
    checks: list[Check]


class Fix(BaseModel):
    id: int
    text: str


class Fixes(BaseModel):
    fixes: list[Fix]


# Dates ----------------------------------------------------------------------------

Day = tuple[int, int, int | None]  # month, day, and the year if it was given


def dates(text: str) -> list[Day]:
    found = []
    for match in _DATES.finditer(text):
        name = match.group(2) or match.group(4)
        if name == "may":  # "you may 2 or 3 times a year", not the month
            continue
        month = _MONTHS.index(name.lower()) + 1
        year = match["y1"] or match["y2"]
        found.append((month, int(match["d1"] or match["d2"]), int(year) if year else None))
    return found


def _typed_dates(text: str) -> list[Day]:
    """Dates as people type them. 3/10/2026 could be either way round, so both count."""
    found = dates(text)
    found += [(int(m), int(d), int(y)) for y, m, d in re.findall(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)]
    for a, b, y in re.findall(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b", text):
        year = int(y) if len(y) == 4 else 2000 + int(y)
        found += [(int(a), int(b), year), (int(b), int(a), year)]
    return found


def _is_known(day: Day, known: Iterable[Day]) -> bool:
    return any(day[:2] == other[:2] and (None in (day[2], other[2]) or day[2] == other[2]) for other in known)


_PERIOD = re.compile(rf"\b(\d+|{'|'.join(NUMBERS)})[\s-]+(?:\w+\s+)?(day|week|month|year)s?\b", re.IGNORECASE)
_TIME_LIMIT = re.compile(
    rf"\b(?:within|limit|deadline|later than|before|up to|you have)\b.*{_PERIOD.pattern}"
    rf"|{_PERIOD.pattern}.*\b(?:limit|deadline)\b",
    re.IGNORECASE,
)
_LEGAL = re.compile(
    r"\b(?:sections?|ss?\.|articles?|schedule|rule)\s*\d|§|\b(?:offence|offense|entitled|liable|imprison\w*)\b",
    re.IGNORECASE,
)


def _periods(text: str) -> set[tuple[str, str]]:
    return {(str(NUMBERS.get(n.lower(), n)), unit.lower()) for n, unit in _PERIOD.findall(text)}


@dataclass(frozen=True)
class Background:
    """What an answer may rest on besides the law."""

    today: str = ""
    said: str = ""  # everything the person wrote
    worked_out: tuple[Deadline, ...] = ()
    missing: tuple[str, ...] = ()  # sections the person named that code couldn't find in the library

    def __str__(self) -> str:
        parts = [f"TODAY: {self.today}", f"WHAT THE PERSON SAID\n{self.said}"]
        if self.worked_out:
            parts.append("DATES WORKED OUT\n" + "\n".join(d.text for d in self.worked_out))
        if self.missing:
            parts.append("ALREADY CHECKED\n" + "\n".join(self.missing))
        return "\n\n".join(parts)

    def explains(self, statement: str) -> bool:
        """Whether a statement can do without a source: it names no section, offence or right, and every
        date and period in it is the person's own, or a deadline that code worked out from the law."""
        days, periods = [*dates(self.today), *_typed_dates(self.said)], _periods(self.said)
        for deadline in self.worked_out:
            last = deadline.last_day
            if deadline.law and _is_known((last.month, last.day, last.year), dates(statement)):
                days.append((last.month, last.day, last.year))
                periods.add((str(deadline.amount), deadline.unit.removesuffix("s")))
        named = "|".join(re.escape(n) for note in self.missing for n in re.findall(r"\b\d+[A-Za-z]*(?=\. )", note))
        rest = re.sub(rf"(?i)\b(?:section|article)\s+(?:{named})\b", "", statement) if named else statement
        return (
            not _LEGAL.search(rest)
            and all(_is_known(day, days) for day in dates(statement))
            and _periods(statement) <= periods
        )


def _known_dates(ledger: Ledger, background: Background) -> list[Day]:
    return _typed_dates(str(background)) + [day for e in ledger for day in dates(f"{e.text} {e.update}")]


def date_problem(answer: str, ledger: Ledger, background: Background) -> str:
    """What to tell a model that did its own sums with dates, or left them to the person. "" if all is well."""
    known = _known_dates(ledger, background)
    if any(not _is_known(day, known) for day in dates(answer)):
        return (
            "Your answer has a date that you worked out yourself. Dates can decide a case, so use calculate_deadline "
            "for it. Then write the whole answer again."
        )
    limits = [s for s in split_statements(answer) if s.cites and _TIME_LIMIT.search(s.text)]
    if limits and not background.worked_out and _typed_dates(background.said):
        return (
            "Your answer gives a time limit, and the person gave a date, but you didn't work out the last day. If the "
            "limit runs from that date, use calculate_deadline and say what the last day is and whether it has "
            "passed. If it runs from something else, say from what. Then write the whole answer again."
        )
    return ""


# The review ---------------------------------------------------------------------


@dataclass
class Review:
    text: str
    confirmed: int = 0  # statements of law whose backing was found in the source
    doubtful: list[str] = field(default_factory=list)  # still not backed after a correction
    corrected: int = 0
    quotes: dict[int, list[str]] = field(default_factory=dict)  # source number -> its words that back the answer
    done: bool = True  # False if the check itself could not run


def find_quote(text: str, quote: str) -> list[str]:
    """The quote as it stands in the text, or nothing if it isn't there. Spacing, punctuation and
    capitals may differ, and "..." may stand for words left out."""
    found = []
    for piece in re.split(r"\.{3,}|…|\[\W*\]", quote):
        words = re.findall(r"\w+", piece)
        if not words:
            continue
        match = re.search(r"\b" + r"\W+".join(map(re.escape, words)) + r"\b", text, re.IGNORECASE)
        if match is None:
            return []
        found.append(match.group())
    return found if sum(len(re.findall(r"\w+", piece)) for piece in found) >= MIN_QUOTE_WORDS else []


def review(llm: LLM, answer: str, ledger: Ledger, trace: Trace, background: Background | None = None) -> Review:
    background = background or Background()
    statements = split_statements(answer)
    if not statements or not len(ledger):
        return Review(answer, done=not statements)
    result = Review(answer)
    texts = {s.id: s.text for s in statements}
    try:
        wrong = _check(llm, statements, texts, ledger, result, trace, background)
    except LLMError:
        log.warning("the answer could not be checked")
        return Review(answer, done=False)
    if wrong:
        before = dict(texts)
        try:
            corrected = _correct(llm, wrong, texts, ledger, trace, background)
            left = [Statement(s.id, texts[s.id]) for s in corrected if texts[s.id]]
            again = _check(llm, left, texts, ledger, result, trace, background) if left else []
            wrong = again + [w for w in wrong if w[0] not in corrected]
            result.corrected = len(corrected)
        except LLMError:  # what is wrong is known all the same, so mark it
            log.warning("the answer could not be corrected")
            texts = before
    for statement, _ in wrong:
        text = texts[statement.id]
        cites = Statement(0, text).cites
        if cites and not any(1 <= n <= len(ledger) for n in cites):
            continue  # citations.py marks these "(no source)"
        result.doubtful.append(re.sub(rf"\s*{_CITES}", "", text).strip())
        texts[statement.id] = _before_full_stop(text, NOT_CONFIRMED)
    result.text = put_back(answer, statements, texts)
    return result


def _check(
    llm: LLM,
    statements: list[Statement],
    texts: dict[int, str],
    ledger: Ledger,
    result: Review,
    trace: Trace,
    background: Background,
) -> list[tuple[Statement, str]]:
    """Returns the statements that fail, each with the reason."""
    rows = "\n".join(f"{s.id}. {s.text}" for s in statements)
    request = f"{_sources(statements, ledger)}\n\n{background}\n\nSTATEMENTS\n{rows}"
    checks = llm.parse(load("verify"), [{"role": "user", "content": request}], Checks, trace).checks
    by_id = {check.id: check for check in checks}
    known = _known_dates(ledger, background)
    wrong = []
    for statement in statements:
        if strange := [day for day in dates(statement.text) if not _is_known(day, known)]:
            days = ", ".join(f"{day} {_MONTHS[month - 1].title()}" for month, day, _ in strange)
            wrong.append((statement, f"Nothing shows where the date {days} comes from. Leave the date out."))
            continue
        check = by_id.get(statement.id)
        if check is None or check.verdict == "no_rule":
            # Nothing to back, unless it points to a source all the same.
            if statement.cites:
                reason = "It points to a source that wasn't shown to back it. If it states no law, drop the number."
                wrong.append((statement, reason))
            elif not background.explains(statement.text):
                reason = (
                    "It says something about the law without a source. "
                    "Return the whole statement with the source's number, or without that part."
                )
                wrong.append((statement, reason))
            continue
        if check.verdict == "supported":
            n, words = _backing(check, statement, ledger)
            if words:
                result.confirmed += 1
                kept = result.quotes.setdefault(n, [])
                kept += [w for w in words if w not in kept]
                if n not in statement.cites:
                    texts[statement.id] = _before_full_stop(texts[statement.id], f"[{n}]")
                continue
            if not statement.cites and background.explains(statement.text):
                continue  # backed by what the person said, or by a worked-out date
            reason = "The words said to back it are not in the source."
        else:
            reason = check.problem or "The sources don't say this."
        wrong.append((statement, reason))
    return wrong


def _backing(check: Check, statement: Statement, ledger: Ledger) -> tuple[int, list[str]]:
    """Which source really holds the quote: the ones the statement cites first."""
    for n in dict.fromkeys([check.source or 0, *statement.cites, *range(1, len(ledger) + 1)]):
        if 1 <= n <= len(ledger):
            exhibit = ledger[n]
            words = find_quote(f"{exhibit.text}\n{exhibit.update}", check.quote or "")
            if words:
                return n, words
    return 0, []


def _correct(
    llm: LLM,
    wrong: list[tuple[Statement, str]],
    texts: dict[int, str],
    ledger: Ledger,
    trace: Trace,
    background: Background,
) -> list[Statement]:
    statements = [statement for statement, _ in wrong]
    rows = "\n".join(f"{s.id}. {s.text}\n   What is wrong: {reason}" for s, reason in wrong)
    request = f"{_sources(statements, ledger)}\n\n{background}\n\nSTATEMENTS\n{rows}"
    fixes = llm.parse(load("repair"), [{"role": "user", "content": request}], Fixes, trace, fast=False).fixes
    by_id = {s.id: s for s in statements}
    corrected = []
    for fix in fixes:
        statement = by_id.get(fix.id)
        if statement and not _is_pasted(fix.text, statement.text, ledger):
            texts[fix.id] = _tidy(fix.text, statement.text)
            corrected.append(by_id.pop(fix.id))
    return corrected


def _is_pasted(text: str, original: str, ledger: Ledger) -> bool:
    """Whether a "correction" is the law copied out instead of an explanation of it."""
    words = len(text.split())
    copied = words > 12 and any(find_quote(f"{e.text}\n{e.update}", re.sub(_CITES, "", text)) for e in ledger)
    return copied or words > 2 * len(original.split()) + 10


def _tidy(text: str, original: str) -> str:
    """One line, so it can't break out of its bullet, with any source number it starts with moved to the end.
    Only a number means "the same statement, but from this source". It is checked again like any other."""
    text = " ".join(text.split())
    if not re.search(r"\w", re.sub(_CITES, "", text)):
        numbers = "".join(re.findall(_CITES, text))
        return _before_full_stop(re.sub(rf"\s*{_CITES}", "", original), numbers) if numbers else ""
    if leading := re.match(rf"(?:{_CITES}\s*)+", text):
        text = text[leading.end() :]
        if text and not re.search(_CITES, text):
            text = _before_full_stop(text, leading.group().replace(" ", ""))
    return text


def _sources(statements: Iterable[Statement], ledger: Ledger) -> str:
    """The sources the statements cite, or if they cite none, all of them up to a limit."""
    cited = {n for s in statements for n in s.cites if 1 <= n <= len(ledger)}
    blocks, size = [], 0
    for exhibit in ledger:
        if cited and exhibit.n not in cited:
            continue
        block = show(exhibit)
        size += len(block)
        if not cited and blocks and size > MAX_UNCITED_CHARS:
            break
        blocks.append(block)
    return "SOURCES\n\n" + "\n\n".join(blocks)


def _before_full_stop(text: str, addition: str) -> str:
    """Add a mark such as "[4]" to the end of a sentence, inside its full stop."""
    text = re.sub(rf"((?:[.!?][\"”’')*_]*)?(?:\s*{_CITES})*)$", lambda m: _join(addition, m.group(1)), text, count=1)
    return re.sub(r"\] \[", "][", text)


def _join(addition: str, ending: str) -> str:
    cites = re.findall(_CITES, ending)
    stop = re.sub(rf"\s*{_CITES}", "", ending)
    return " " + "".join(cites) + (" " if cites and not addition.startswith("[") else "") + addition + stop
