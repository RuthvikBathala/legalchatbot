"""Check an answer against the sources it was given.

A model told to cite only its sources mostly does. For a legal tool "mostly"
isn't enough, so the finished answer also goes through plain code. A statement whose
only source doesn't exist is marked "(no source)", and any section it names that
the assistant never read is reported to the reader.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .evidence import Ledger

_NUMBER = r"\d+[A-Za-z]{0,2}(?:[.\-–]\d+[A-Za-z]{0,2})*"
_CITATION = re.compile(r"\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\](?!\()")
_REFERENCE = re.compile(
    rf"(?:\b(?:sections?|sec\.|ss?\.|articles?|art\.|clauses?|rules?)\s*|§+\s*)({_NUMBER})"
    # The lookahead keeps "section 5 and 30 days" and "§ 207 and 29 U.S.C." from reading as lists.
    rf"((?:\s*(?:,|and|or|to|&)\s*{_NUMBER}\b(?!\s*(?:U\.S\.C|days?|weeks?|months?|years?|hours?|per|%)))*)",
    re.IGNORECASE,
)


NO_SOURCE = "(no source)"
_UNITS = {"article": "Article", "art": "Article", "rule": "Rule", "clause": "Clause", "§": "§"}


@dataclass(frozen=True)
class CheckedAnswer:
    text: str
    cited: list[int]  # source numbers used, starting at 1, in order of first use
    unsupported: list[str]  # provisions named in the answer but absent from the sources
    unsourced: int = 0  # statements marked NO_SOURCE because the source they cite doesn't exist


def check_answer(text: str, ledger: Ledger, told: str = "") -> CheckedAnswer:
    """`told` is what else the model was told about sections, such as which ones the library lacks."""
    cited: list[int] = []
    unsourced = 0

    def keep_real(match: re.Match) -> str:
        nonlocal unsourced
        numbers = [int(n) for n in re.findall(r"\d+", match.group(1))]
        real = [n for n in numbers if 1 <= n <= len(ledger)]
        cited.extend(n for n in real if n not in cited)
        # "[1][9]" still has a real source, but "[9]" alone leaves the statement with none.
        if not real and not _beside_a_real_one(match, len(ledger)):
            unsourced += 1
            return NO_SOURCE
        return "".join(f"[{n}]" for n in real)

    cleaned = _CITATION.sub(keep_real, text)
    cleaned = re.sub(r"[ \t]+([.,;:])(?=\s|$)", r"\1", cleaned)
    cleaned = cleaned.replace("![", "[")  # an answer has no reason to load an image
    return CheckedAnswer(cleaned.strip(), cited, _unsupported(cleaned, ledger, told), unsourced)


def _beside_a_real_one(match: re.Match, count: int) -> bool:
    """Whether this marker belongs to a run such as "[1][9]" that has a real source in it."""
    before = re.search(r"(?:\[[\d\s,;]+\]\s*)+$", match.string[: match.start()])
    after = re.match(r"(?:\s*\[[\d\s,;]+\])+(?!\()", match.string[match.end() :])
    run = (before.group(0) if before else "") + (after.group(0) if after else "")
    return any(1 <= int(n) <= count for n in re.findall(r"\d+", run))


def _unsupported(text: str, ledger: Ledger, told: str) -> list[str]:
    known = {n.lower() for n in re.findall(_NUMBER, told)}
    for exhibit in ledger:
        known.add(exhibit.number.lower())
        printed = f"{exhibit.heading} {exhibit.text} {exhibit.update}"
        known.update(n.lower() for n in re.findall(_NUMBER, printed))
    missing: list[str] = []
    for match in _REFERENCE.finditer(text):
        first, rest = match.group(1), match.group(2) or ""
        word = re.match(r"[A-Za-z§]+", match.group(0)).group(0).rstrip("s").lower()
        unit = _UNITS.get(word, "Section")
        for number in [first, *re.findall(_NUMBER, rest)]:
            name = f"{unit} {number}"
            if number.lower() not in known and name not in missing:
                missing.append(name)
    return missing
