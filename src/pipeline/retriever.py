"""Step 2: find the sections of law that bear on the situation.

Two searches run side by side: by meaning (embeddings) and by words (full
text). Their rankings are then merged, which finds both "my boss won't pay me"
and "section 66C".
"""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import faiss

from src.library.embedder import embed_queries
from src.library.sources import INDEX_DIR, Country, Source

# Set from evals/run.py, not by feel. If even the best match is below MIN_BEST,
# nothing in the library fits. It is set low so that no covered question is cut
# off, which lets some misses through: the answer prompt is the second guard.
# Below MIN_SIMILARITY a passage is noise.
MIN_BEST = 0.68
MIN_SIMILARITY = 0.60
WORD_WEIGHT = 0.25  # everyday words such as "phone" or "beats" mislead the word search
TOPIC_BONUS = 1.15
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
_NAME_FILLER = frozenset({"act", "and", "bill", "cth", "of", "the"})
NAMED_SECTION_BONUS = 1.0  # far above any search rank: they asked for this section by name


@dataclass(frozen=True)
class Passage:
    source: Source
    number: str
    heading: str
    page: int
    text: str
    similarity: float

    @property
    def label(self) -> str:
        """How the passage is cited, for example "Fraud Act 2006, Section 2"."""
        unit = self.source.unit
        if re.search(r"Schedule|Annex", self.number):
            return f"{self.source.short}, {self.number}"
        if unit in ("§", "Rule"):
            return f"{self.source.short} {'§ ' if unit == '§' else ''}{self.number}"
        return f"{self.source.short}, {unit} {self.number}"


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

    def search(
        self,
        queries: list[str],
        topics: list[str] | None = None,
        limit: int = 8,
        own_words: bool = False,
    ) -> list[Passage]:
        """Best passages first. Everyday wording always scores lower than legal wording, so
        with own_words=True nothing is cut off and more sections get a place."""
        min_best, min_similarity = (0.0, 0.0) if own_words else (MIN_BEST, MIN_SIMILARITY)
        queries = [q.strip() for q in queries if q and q.strip()]
        if not queries:
            return []
        wanted_topics = set(topics or [])
        scores: dict[int, float] = defaultdict(float)
        similarity: dict[int, float] = {}

        vectors = embed_queries(queries)
        found_similarity, found_ids = self._vectors.search(vectors, CANDIDATES)
        for row_similarity, row_ids in zip(found_similarity, found_ids, strict=True):
            for rank, (value, passage_id) in enumerate(zip(row_similarity, row_ids, strict=True)):
                if passage_id >= 0:
                    scores[int(passage_id)] += 1 / (60 + rank)
                    similarity[int(passage_id)] = max(similarity.get(int(passage_id), 0.0), float(value))

        with self._lock:
            named = {i for query in queries for i in self._named_sections(query)}
            for passage_id in named:
                scores[passage_id] += NAMED_SECTION_BONUS
            for query in queries:
                for rank, passage_id in enumerate(self._word_search(query)):
                    scores[passage_id] += WORD_WEIGHT / (60 + rank)
            missing = [i for i in scores if i not in similarity]
            for passage_id in missing:
                vector = self._vectors.reconstruct(passage_id)
                similarity[passage_id] = float((vectors @ vector).max())
            if not named and max(similarity.values(), default=0.0) < min_best:
                return []
            rows = self._rows([i for i in scores if i in named or similarity[i] >= min_similarity])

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
            chosen.append(Passage(self._sources[source_id], number, heading, page, text, similarity[passage_id]))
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
            name = set(re.findall(r"[a-z0-9]+", source.short.lower())) - _NAME_FILLER
            name = {word for word in name if not re.fullmatch(r"\d{4}", word)}
            if name and name <= words:
                for number in numbers:
                    rows = self._db.execute(
                        "SELECT id FROM passages WHERE source_id = ? AND number = ? COLLATE NOCASE ORDER BY id LIMIT ?",
                        (source.id, number, PER_SECTION),
                    )
                    found += [row[0] for row in rows]
        return found

    def _word_search(self, query: str) -> list[int]:
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in _STOPWORDS and len(w) > 1]
        if not words:
            return []
        match = " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
        cursor = self._db.execute(
            "SELECT rowid FROM search WHERE search MATCH ? ORDER BY bm25(search, 3.0, 1.0) LIMIT ?", (match, CANDIDATES)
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
