"""The law found so far in one conversation, numbered so that it can be cited.

A section keeps its number for the whole conversation. If the assistant first sees one
passage of a section and later reads the rest, the same number then covers both.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date

from src.library.search import Passage
from src.library.sources import Source

GAP = "\n[...]\n"


@dataclass
class Exhibit:
    """One section, as far as the assistant has read it."""

    n: int
    source: Source
    number: str
    heading: str
    page: int
    parts: dict[int, str] = field(default_factory=dict)  # passage id -> text
    place: str = ""  # the Part or Division it is in, which "this Division" in its text refers to

    @property
    def label(self) -> str:
        return self.source.label(self.number)

    @property
    def text(self) -> str:
        pieces, last = [], None
        for passage_id in sorted(self.parts):
            if last is not None:
                pieces.append("\n" if passage_id == last + 1 else GAP)
            pieces.append(self.parts[passage_id])
            last = passage_id
        return "".join(pieces)

    @property
    def title(self) -> str:
        """The line above the text, as the model sees it."""
        heading = f" ({self.heading})" if self.heading else ""
        status = "OUTDATED: " if self.source.outdated else "text as of "
        place = f", in {self.place}" if self.place else ""
        return f"[{self.n}] {self.label}{heading}{place}, {status}{self.source.as_of}"

    @property
    def update(self) -> str:
        return self.source.update(self.number)


@dataclass(frozen=True)
class Deadline:
    """A last day worked out by code."""

    text: str  # as the model saw it
    last_day: date
    amount: int
    unit: str  # "days", "weeks", "months" or "years"
    law: str  # the section that sets a limit of this length, or "" if none has been read


class Ledger:
    def __init__(self) -> None:
        self._by_key: dict[tuple[str, str], Exhibit] = {}
        self.dates: list[Deadline] = []

    def add(self, passage: Passage) -> Exhibit:
        key = (passage.source.id, passage.number)
        exhibit = self._by_key.get(key)
        if exhibit is None:
            number = len(self._by_key) + 1
            exhibit = Exhibit(
                number, passage.source, passage.number, passage.heading, passage.page, place=passage.place
            )
            self._by_key[key] = exhibit
        exhibit.parts[passage.id] = passage.text
        return exhibit

    def find(self, source: Source, number: str) -> Exhibit | None:
        return self._by_key.get((source.id, number))

    def __iter__(self) -> Iterator[Exhibit]:
        return iter(self._by_key.values())

    def __len__(self) -> int:
        return len(self._by_key)

    def __getitem__(self, n: int) -> Exhibit:
        """By citation number, starting at 1."""
        if n < 1:
            raise IndexError(n)
        return list(self._by_key.values())[n - 1]


def show(exhibit: Exhibit, text: str | None = None) -> str:
    update = f"\nUPDATE: {exhibit.update}" if exhibit.update else ""
    return f"{exhibit.title}{update}\n{exhibit.text if text is None else text}"
