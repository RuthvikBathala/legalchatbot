"""Build the search index from the PDFs in data/.

    python -m src.library.build            # every country
    python -m src.library.build uk india   # only these

Each country gets two plain files in index/<country>/:
  library.sqlite   the passages, their citations and a full-text index
  vectors.faiss    one embedding per passage
  places.json      which Part or Division each section is in, where the law prints that
None of them can run code when it is opened, unlike the pickles used before.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np

from .embedder import DIMENSIONS, embed_passages
from .extract import extract
from .sources import DATA_DIR, INDEX_DIR, Country, countries

SCHEMA = """
CREATE TABLE passages (
    id INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL,
    number TEXT NOT NULL,
    heading TEXT NOT NULL,
    page INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE VIRTUAL TABLE search USING fts5(
    heading, text, content='passages', content_rowid='id', tokenize='porter unicode61'
);
"""


def collect(country: Country) -> tuple[list[tuple], list[str], dict]:
    """Return database rows, the text to embed in the same order, and {law: {place: [sections]}}."""
    rows, texts, places = [], [], {}
    for source in country.sources:
        sections = extract(DATA_DIR / country.code / source.file, source.parser, source.pages)
        before = len(rows)
        for section in sections:
            if section.number in source.skip:
                continue
            if section.place:
                places.setdefault(source.id, {}).setdefault(section.place, []).append(section.number)
            for page, text in section.chunks:
                rows.append((len(rows), source.id, section.number, section.heading, page, text))
                texts.append(f"{source.short}, {section.number}. {section.heading}\n{text}")
        if len(rows) == before:
            raise RuntimeError(f"No sections found in {source.file}. Is the parser right?")
        print(f"  {source.short}: {len(sections)} sections, {len(rows) - before} passages", flush=True)
    return rows, texts, places


def previous_vectors(country: Country) -> dict[tuple[str, str, str, str], np.ndarray]:
    """Vectors from the last build, so unchanged passages aren't embedded again."""
    folder = INDEX_DIR / country.code
    try:
        connection = sqlite3.connect(f"file:{folder / 'library.sqlite'}?mode=ro", uri=True)
        rows = connection.execute("SELECT source_id, number, heading, text FROM passages ORDER BY id").fetchall()
        connection.close()
        index = faiss.read_index(str(folder / "vectors.faiss"))
    except (sqlite3.Error, RuntimeError):
        return {}
    if index.ntotal != len(rows) or index.d != DIMENSIONS:
        return {}
    return dict(zip(rows, index.reconstruct_n(0, index.ntotal), strict=True))


def write_places(places: dict, out: Path) -> None:
    """One Part or Division a line, so that a change can be read in a diff."""
    (out / "places.json").write_text(json.dumps(places, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def build(country: Country, fresh: bool = False) -> None:
    started = time.time()
    print(f"[{country.code}] reading", flush=True)
    rows, texts, places = collect(country)

    # Embedding similar lengths together avoids padding and is much faster.
    known = {} if fresh else previous_vectors(country)
    vectors = np.zeros((len(texts), DIMENSIONS), dtype="float32")
    new = []
    for i, (_, source_id, number, heading, _, text) in enumerate(rows):
        vector = known.get((source_id, number, heading, text))
        if vector is None:
            new.append(i)
        else:
            vectors[i] = vector
    print(f"[{country.code}] {len(rows) - len(new)} passages unchanged, {len(new)} to embed", flush=True)
    order = sorted(new, key=lambda i: len(texts[i]))
    step = 512
    for at in range(0, len(order), step):
        part = order[at : at + step]
        vectors[part] = embed_passages([texts[i] for i in part])
        print(f"[{country.code}] embedded {min(at + step, len(order))}/{len(order)}", flush=True)

    out = INDEX_DIR / country.code
    out.mkdir(parents=True, exist_ok=True)

    index = faiss.IndexScalarQuantizer(DIMENSIONS, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    index.train(vectors)
    index.add(vectors)

    with tempfile.TemporaryDirectory(dir=out) as folder:
        database = Path(folder) / "library.sqlite"
        connection = sqlite3.connect(database)
        connection.executescript(SCHEMA)
        connection.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?)", rows)
        connection.execute("INSERT INTO search(search) VALUES ('rebuild')")
        connection.commit()
        connection.execute("INSERT INTO search(search) VALUES ('optimize')")
        connection.commit()
        connection.execute("VACUUM")
        connection.close()
        faiss.write_index(index, str(Path(folder) / "vectors.faiss"))
        write_places(places, out)
        os.replace(database, out / "library.sqlite")
        os.replace(Path(folder) / "vectors.faiss", out / "vectors.faiss")
    print(f"[{country.code}] done: {len(rows)} passages in {time.time() - started:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the law library index.")
    parser.add_argument("countries", nargs="*", help="country codes, default all")
    parser.add_argument("--fresh", action="store_true", help="embed everything again (after changing the model)")
    options = parser.parse_args()
    chosen = options.countries or list(countries())
    unknown = set(chosen) - set(countries())
    if unknown:
        parser.error(f"unknown country: {', '.join(sorted(unknown))}. Known: {', '.join(countries())}")
    for code in chosen:
        build(countries()[code], fresh=options.fresh)


if __name__ == "__main__":
    main()
