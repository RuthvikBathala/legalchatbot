"""Read cross-references, such as "section 94" or "Article 17(2)", out of the text of a law.

Law is written as a web. Section 94 of one Act gives a right, and section 108 says who
doesn't have it. Search alone often finds the first and misses the second.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from .sources import Source

_NUMBER = r"\d+[A-Za-z]{0,3}(?:[.\-–]\d+[A-Za-z]{0,2})*"
_ONE = rf"{_NUMBER}(?:\([0-9A-Za-z]+\))*"
_REFERENCE = re.compile(
    # Canada and Australia write "subsection 251.01(1)" for what others call "section 251.01(1)".
    rf"\b(?:(?:sub)?sections?|articles?|rules?)\s+({_ONE}(?:(?:,\s*(?:and|or)?|\s+(?:and|or|to))\s*{_ONE})*)"
    # Only looked at, not used up: "section 5 of the Fraud Act 2006 or section 6 of this Act" has two.
    r"(?:(?=\s+of\s+((?:this|that|title|the)\b[^,;.()\[\]\n—]{0,90})))?",
    re.IGNORECASE,
)
_FILLER = frozenset({"act", "and", "bill", "cth", "of", "the"})


def name_words(source: Source) -> set[str]:
    """The words that tell this law from the others, without the year."""
    words = set(re.findall(r"[a-z0-9]+", source.short.lower())) - _FILLER
    return {word for word in words if not re.fullmatch(r"\d{4}", word)}


def references(text: str, here: Source | None, sources: Iterable[Source]) -> Iterator[tuple[Source, str]]:
    """Every (law, section number) the text points to, among the laws we hold. A reference
    to a law we don't hold is left out, never mistaken for a section of this one. `here` is the
    law the text is from, if it is from one."""
    sources = tuple(sources)
    for match in _REFERENCE.finditer(text):
        law = _law(match.group(2) or "", here, sources)
        if law:
            for number in re.findall(_NUMBER, re.sub(r"\([^)]*\)", "", match.group(1))):
                yield law, number


def named_by(person: str, sources: Iterable[Source]) -> list[tuple[Source, str]]:
    """The sections someone names together with a law we hold, in the ways people write them:
    "section 5 of the Fraud Act", "s.5 Fraud Act 2006", "article 17 GDPR"."""
    text = re.sub(r"\b(?:ss?|secs?)\.?\s*(?=\d)", "section ", person, flags=re.IGNORECASE)
    text = re.sub(r"\bart\.?\s*(?=\d)", "article ", text, flags=re.IGNORECASE)
    text = re.sub(rf"\b((?:section|article)s?\s+{_ONE})\s+(?:of\s+)?(?!of\b|the\b)(?=[A-Z\d])", r"\1 of the ", text)
    return list(dict.fromkeys(references(text, None, sources)))


def _law(tail: str, here: Source | None, sources: tuple[Source, ...]) -> Source | None:
    tail = re.split(r"\b(?:(?:sub)?sections?|articles?|rules?)\b", tail.strip().lower())[0]
    if not tail or tail.startswith("this"):
        return here
    if title := re.match(r"title (\d+)", tail):
        return next((s for s in sources if s.short.startswith(f"{title.group(1)} U.S.C")), None)
    # "section 5 of the Limitation Act 1980", but also "section 5 of the person's notice".
    if re.search(r"\b(?:act|code|sanhita|adhiniyam|regulation|constitution|directive|charter|gdpr)\b", tail):
        words = set(re.findall(r"[a-z0-9]+", tail))
        named = [s for s in sources if name_words(s) and name_words(s) <= words]
        year = re.search(r"\b\d{4}\b", tail)
        named = [s for s in named if not year or year.group(0) in s.short or not re.search(r"\d{4}", s.short)]
        return max(named, key=lambda s: len(name_words(s)), default=None)
    return None if tail.startswith("that") else here
