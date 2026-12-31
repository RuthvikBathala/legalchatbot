"""Find and read the law of one country.

`search` runs two searches side by side, by meaning (embeddings) and by words (full
text), and merges the rankings. That finds both "my boss won't pay me" and "section 66C".
The rest opens a whole section, follows its cross-references both ways, and finds where
a word is defined.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import faiss

from .embedder import embed_queries
from .references import name_words, references
from .sources import INDEX_DIR, Country, Source

# Set from evals/run.py, not by feel. If even the best match is below MIN_BEST,
# nothing in the library fits. It is set low so that no covered question is cut
# off, which lets some misses through: the answer prompt is the second guard.
# Below MIN_SIMILARITY a passage is noise.
MIN_BEST = 0.68
MIN_SIMILARITY = 0.60
WORD_WEIGHT = 0.25  # everyday words such as "phone" or "beats" mislead the word search
TOPIC_BONUS = 1.15
EXACT_KEPT = 3  # best word matches inside one law that are kept whatever their similarity
PER_SECTION = 2
CANDIDATES = 40

_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        "a an and any are as at be been by can did do does for from had has have he her his how i if in is it its me "
        "my no not of on or our she should so that the their them they this to under was we were what when where "
        "which who will with would you your law legal act section",
    )
)

_SECTION = re.compile(
    r"(?:\b(?:sections?|sec\.?|ss?\.|articles?|art\.|rules?|clauses?|regulations?)|§+)\s*(\d+[a-z]{0,3}(?:[.-]\d+)*)\b",
    re.IGNORECASE,
)
_SECTION_WORD = r"^\s*(?:(?:sections?|sec|ss?|articles?|art|rules?)\b\.?|§+)\s*"
# Sections about the law itself. They mention many others and seldom matter to a person.
HOUSEKEEPING = re.compile(r"amend|repeal|commencement|transitional|short title", re.IGNORECASE)
NAMED_SECTION_BONUS = 1.0  # far above any search rank: they asked for this section by name


@dataclass(frozen=True)
class Passage:
    source: Source
    number: str
    heading: str
    page: int
    text: str
    similarity: float
    id: int = 0
    place: str = ""  # "Part III, Division XIV: Unjust Dismissal"

    @property
    def label(self) -> str:
        return self.source.label(self.number)


@dataclass(frozen=True)
class Section:
    """A whole section: its passages in order."""

    source: Source
    number: str
    heading: str
    passages: tuple[Passage, ...]

    @property
    def label(self) -> str:
        return self.source.label(self.number)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.passages)


def _read_places(path: Path) -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    laws = json.loads(path.read_text(encoding="utf-8"))
    return {(law, n): place for law, places in laws.items() for place, numbers in places.items() for n in numbers}


class Library:
    """The index of one country. Safe to share between visitors."""

    def __init__(self, country: Country, folder: Path | None = None):
        folder = folder or INDEX_DIR / country.code
        database = folder / "library.sqlite"
        if not database.exists():
            raise FileNotFoundError(f"No index for {country.code}. Run: python -m src.library.build {country.code}")
        self.country = country
        self._sources = {s.id: s for s in country.sources}
        self._vectors = faiss.read_index(str(folder / "vectors.faiss"))
        self._db = sqlite3.connect(f"file:{database}?mode=ro&immutable=1", uri=True, check_same_thread=False)
        self._lock = threading.Lock()
        self._places = _read_places(folder / "places.json")

    def search(
        self,
        queries: list[str],
        topics: list[str] | None = None,
        limit: int = 8,
        own_words: bool = False,
        source: Source | None = None,
    ) -> list[Passage]:
        """Best passages first, from one law if `source` is given. Everyday wording always scores
        lower than legal wording, so with own_words=True nothing is cut off and more sections get
        a place. Inside one law, a passage that holds the very words is kept however low it scores:
        a single word such as "manager" is close in meaning to nothing."""
        min_best, min_similarity = (0.0, 0.0) if own_words else (MIN_BEST, MIN_SIMILARITY)
        exact: set[int] = set()
        if source:
            min_best = 0.0
        queries = [q.strip() for q in queries if q and q.strip()]
        if not queries:
            return []
        wanted_topics = set(topics or [])
        scores: dict[int, float] = defaultdict(float)
        similarity: dict[int, float] = {}

        vectors = embed_queries(queries)
        only = self._ids_of(source) if source else None
        found_similarity, found_ids = self._vectors.search(vectors, CANDIDATES, params=only and only[0])
        for row_similarity, row_ids in zip(found_similarity, found_ids, strict=True):
            for rank, (value, passage_id) in enumerate(zip(row_similarity, row_ids, strict=True)):
                if passage_id >= 0:
                    scores[int(passage_id)] += 1 / (60 + rank)
                    similarity[int(passage_id)] = max(similarity.get(int(passage_id), 0.0), float(value))

        with self._lock:
            named = {i for query in queries for i in self._named_sections(query)}
            if only:
                named = {i for i in named if only[1][0] <= i <= only[1][1]}
            for passage_id in named:
                scores[passage_id] += NAMED_SECTION_BONUS
            for query in queries:
                for rank, passage_id in enumerate(self._word_search(query, only and only[1])):
                    scores[passage_id] += WORD_WEIGHT / (60 + rank)
                    if source and rank < EXACT_KEPT:
                        exact.add(passage_id)
            missing = [i for i in scores if i not in similarity]
            for passage_id in missing:
                vector = self._vectors.reconstruct(passage_id)
                similarity[passage_id] = float((vectors @ vector).max())
            if not named and max(similarity.values(), default=0.0) < min_best:
                return []
            rows = self._rows([i for i in scores if i in named or i in exact or similarity[i] >= min_similarity])

        def rank_score(passage_id: int) -> float:
            source = self._sources[rows[passage_id][0]]
            return scores[passage_id] * (TOPIC_BONUS if wanted_topics & set(source.topics) else 1.0)

        chosen: list[Passage] = []
        per_section: dict[tuple[str, str], int] = defaultdict(int)
        for passage_id in sorted(rows, key=rank_score, reverse=True):
            source_id, number, heading, page, text = rows[passage_id]
            if per_section[source_id, number] >= (1 if own_words else PER_SECTION):
                continue
            per_section[source_id, number] += 1
            source = self._sources[source_id]
            chosen.append(
                Passage(
                    source, number, heading, page, text, similarity[passage_id], passage_id, self._place(source, number)
                )
            )
            if len(chosen) == limit:
                break
        return chosen

    def _named_sections(self, query: str) -> list[int]:
        """Passages for "section 66C of the Information Technology Act". People copy these from
        letters and charge sheets. The Act must be named, as most Acts have a section 8."""
        numbers = _SECTION.findall(query)
        if not numbers:
            return []
        words = set(re.findall(r"[a-z0-9]+", query.lower()))
        found = []
        for source in self._sources.values():
            name = name_words(source)
            if name and name <= words:
                for number in numbers:
                    rows = self._db.execute(
                        "SELECT id FROM passages WHERE source_id = ? AND number = ? COLLATE NOCASE ORDER BY id LIMIT ?",
                        (source.id, number, PER_SECTION),
                    )
                    found += [row[0] for row in rows]
        return found

    def _ids_of(self, source: Source) -> tuple[faiss.SearchParameters, tuple[int, int]]:
        """Each law's passages were stored together, so a range of ids is enough to pick it out."""
        first, last = self._query("SELECT MIN(id), MAX(id) FROM passages WHERE source_id = ?", (source.id,))[0]
        return faiss.SearchParameters(sel=faiss.IDSelectorRange(first, last + 1)), (first, last)

    def _word_search(self, query: str, ids: tuple[int, int] | None = None) -> list[int]:
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in _STOPWORDS and len(w) > 1]
        if not words:
            return []
        match = " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
        first, last = ids or (0, self._vectors.ntotal)
        cursor = self._db.execute(
            "SELECT rowid FROM search WHERE search MATCH ? AND rowid BETWEEN ? AND ? "
            "ORDER BY bm25(search, 3.0, 1.0) LIMIT ?",
            (match, first, last, CANDIDATES),
        )
        return [row[0] for row in cursor]

    def _rows(self, ids: list[int]) -> dict[int, tuple]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        cursor = self._db.execute(
            f"SELECT id, source_id, number, heading, page, text FROM passages WHERE id IN ({marks})", ids
        )
        return {row[0]: row[1:] for row in cursor if row[1] in self._sources}

    def _place(self, source: Source, number: str) -> str:
        return self._places.get((source.id, number), "")

    # Reading ----------------------------------------------------------------

    def find_source(self, name: str) -> Source | None:
        """A law by the name a person or a model would use."""
        wanted = re.sub(r"\busc\b", "u.s.c.", name.strip().casefold())
        for source in self.country.sources:
            if wanted in (source.short.casefold(), source.title.casefold(), source.id.casefold()):
                return source
        words = set(re.findall(r"[a-z0-9]+", wanted))
        close = [s for s in self.country.sources if name_words(s) and name_words(s) <= words]
        return max(close, key=lambda s: len(name_words(s)), default=None)

    def section(self, source: Source, number: str) -> Section | None:
        """Open a section. "s. 13(2)(a)", "§ 1030" and "300e-17" all work."""
        number = re.sub(_SECTION_WORD, "", number, flags=re.IGNORECASE)
        number = re.sub(r"\s*\(.*$", "", number).strip()
        for attempt in (number, number.replace("-", "–")):
            rows = self._query(
                "SELECT id, number, heading, page, text FROM passages "
                "WHERE source_id = ? AND number = ? COLLATE NOCASE ORDER BY id",
                (source.id, attempt),
            )
            if rows:
                passages = tuple(
                    Passage(source, n, h, page, text, 1.0, i, self._place(source, n)) for i, n, h, page, text in rows
                )
                return Section(source, rows[0][1], rows[0][2], passages)
        return None

    def points_to(self, section: Section, limit: int = 10) -> list[tuple[Source, str, str]]:
        """Sections this one refers to: (law, number, heading)."""
        found = dict.fromkeys(references(section.text, section.source, self.country.sources))
        found.pop((section.source, section.number), None)
        return self._with_headings(found, limit)

    def pointed_at_by(self, section: Section, limit: int = 10) -> list[tuple[Source, str, str]]:
        """Sections that mention this one. Exceptions, time limits and penalties often sit there."""
        unit = {"Article": "article", "Rule": "rule"}.get(section.source.unit, "section")
        words = re.sub(r"\W+", " ", section.number)
        sql = (
            "SELECT p.source_id, p.number, p.text FROM search JOIN passages p ON p.id = search.rowid "
            "WHERE search MATCH ?"
        )
        rows = self._query(f"{sql} ORDER BY p.id LIMIT 400", (f'text : "{unit} {words}"',))
        # "subsection 251.01(1)" is a link too. The index can't tell it from "subsection (2)", so look at the text.
        plain = f"%subsection {section.number}(%"
        rows += self._query(f"{sql} AND p.text LIKE ? LIMIT 400", (f'text : "subsection {words}"', plain))
        rows = list(dict.fromkeys(rows))
        mentions: dict[tuple[Source, str], int] = defaultdict(int)
        for source_id, number, text in rows:
            here = self._sources.get(source_id)
            if here and (here, number) != (section.source, section.number):
                hits = references(text, here, self.country.sources)
                count = sum(law == section.source and n.lower() == section.number.lower() for law, n in hits)
                if count:
                    mentions[here, number] += count
        ranked = sorted(mentions, key=lambda k: (k[0] != section.source, -mentions[k]))
        found = self._with_headings(ranked, len(ranked))
        found.sort(key=lambda item: bool(HOUSEKEEPING.search(item[2])))
        return found[:limit]

    def definitions(self, term: str, source: Source | None = None, limit: int = 4) -> list[Passage]:
        """Passages that say what a word means."""
        words = re.findall(r"\w+", term.lower())
        if not words:
            return []
        rows = self._query(
            "SELECT p.id, p.source_id, p.number, p.heading, p.page, p.text FROM search "
            "JOIN passages p ON p.id = search.rowid WHERE search MATCH ? ORDER BY bm25(search, 3.0, 1.0) LIMIT 300",
            (f'text : "{" ".join(words)}"',),
        )
        wanted = r"\W+".join(map(re.escape, words))
        says = re.compile(
            rf"[\"“'‘]{wanted}[\"”'’](?:[^.;“\"]{{0,120}}?)\b(?:means?|includes?|has the (?:same )?meaning)\b"
            rf"|\bterm\W+{wanted}\W+means?\b|\b{wanted}\W+means\b|\({wanted}\)|\ban? {wanted}\b[^.;]{{0,30}}\bif\b",
            re.IGNORECASE,
        )
        found = []
        for passage_id, source_id, number, heading, page, text in rows:
            law = self._sources.get(source_id)
            if law and (source is None or law == source) and says.search(text):
                found.append(Passage(law, number, heading, page, text, 1.0, passage_id, self._place(law, number)))
        titled = re.compile(rf"^{wanted}$|defin|interpret|meaning", re.IGNORECASE)
        found.sort(key=lambda p: not titled.search(p.heading))
        return found[:limit]

    def _with_headings(self, keys: Iterable[tuple[Source, str]], limit: int) -> list[tuple[Source, str, str]]:
        found = []
        for source, number in keys:
            rows = self._query(
                "SELECT number, heading FROM passages WHERE source_id = ? AND number = ? COLLATE NOCASE LIMIT 1",
                (source.id, number),
            )
            if rows:
                found.append((source, *rows[0]))
            if len(found) == limit:
                break
        return found

    def _query(self, sql: str, values: tuple) -> list[tuple]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()
