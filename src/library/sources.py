"""Read data/sources.json, the verified list of what is in the library."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
MANIFEST = DATA_DIR / "sources.json"


@dataclass(frozen=True)
class Source:
    id: str
    file: str
    parser: str
    short: str  # name used in citations
    title: str  # full name shown to people
    unit: str  # "Section", "Article", "§" or "Rule"
    as_of: str
    url: str
    topics: tuple[str, ...]
    outdated: bool = False
    pages: tuple[int, int] | None = None
    skip: tuple[str, ...] = ()
    updates: tuple[tuple[frozenset[str], str], ...] = ()  # changes the printed text doesn't show yet

    def label(self, number: str) -> str:
        """How a section is cited, for example "Fraud Act 2006, Section 2"."""
        if re.search(r"Schedule|Annex", number):
            return f"{self.short}, {number}"
        if self.unit in ("§", "Rule"):
            return f"{self.short} {'§ ' if self.unit == '§' else ''}{number}"
        return f"{self.short}, {self.unit} {number}"

    def update(self, number: str) -> str:
        return " ".join(text for sections, text in self.updates if number in sections)

    def link(self, number: str) -> str:
        """Where to check a section. legislation.gov.uk has an address for each one."""
        if self.parser != "uk":
            return self.url
        kind, _, rest = number.lower().rpartition(" ")
        return (
            f"{self.url}/schedule/{rest.upper()}"
            if kind
            else f"{self.url}/{'schedule' if rest == 'schedule' else f'section/{number}'}"
        )


@dataclass(frozen=True)
class Country:
    code: str
    name: str
    demonym: str
    scope: str
    ask_region: str
    sources: tuple[Source, ...]

    def source(self, source_id: str) -> Source:
        return next(s for s in self.sources if s.id == source_id)

    def covering(self, topics: list[str]) -> list[Source]:
        """Sources that deal with any of these legal areas."""
        return [s for s in self.sources if set(topics) & set(s.topics)]


@lru_cache
def countries() -> dict[str, Country]:
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = {}
    for code, entry in raw.items():
        sources = tuple(
            Source(
                id=s.get("id") or s["file"].split(".")[0],
                file=s["file"],
                parser=s["parser"],
                short=s["short"],
                title=s["title"],
                unit=s["unit"],
                as_of=s["as_of"],
                url=s["url"],
                topics=tuple(s["topics"]),
                outdated=s.get("outdated", False),
                pages=tuple(s["pages"]) if "pages" in s else None,
                skip=tuple(s.get("skip", ())),
                updates=tuple((frozenset(u["sections"]), u["text"]) for u in s.get("updates", ())),
            )
            for s in entry["sources"]
        )
        result[code] = Country(code, entry["name"], entry["demonym"], entry["scope"], entry["ask_region"], sources)
    return result
