"""Runs against the real index in index/."""

import json
from pathlib import Path

import pytest

from src.library.sources import countries
from src.pipeline.retriever import Library

EVAL = json.loads((Path(__file__).parents[1] / "evals/retrieval.json").read_text(encoding="utf-8"))


def test_finds_the_right_section(uk_library):
    found = uk_library.search(["fraud by false representation"], topics=["criminal_law"])
    assert found[0].label == "Fraud Act 2006, Section 2"
    assert found[0].page > 0


def test_finds_a_section_by_its_words(uk_library):
    found = uk_library.search(["time limits for actions to enforce advowsons"])
    assert found[0].label == "Limitation Act 1980, Section 25"


@pytest.mark.parametrize(
    ("code", "query", "label"),
    [
        ("uk", "s. 47 Offences against the Person Act 1861", "Offences against the Person Act 1861, Section 47"),
        ("india", "Section 66C of the Information Technology Act", "Information Technology Act, 2000, Section 66C"),
        ("eu", "what does article 17 gdpr mean", "GDPR, Article 17"),
        ("canada", "Criminal Code section 264.1", "Criminal Code, Section 264.1"),
        ("usa", "18 U.S.C. § 1030", "18 U.S.C. § 1030"),
    ],
)
def test_finds_a_section_by_its_number(code, query, label):
    assert Library(countries()[code]).search([query])[0].label == label


def test_says_nothing_when_the_library_lacks_the_law():
    assert Library(countries()["canada"]).search(["residential tenancy rent increase guideline"]) == []


def test_one_section_cannot_fill_the_results(uk_library):
    labels = [p.label for p in uk_library.search(["discretionary exclusion of time limit personal injury"], limit=8)]
    assert max(labels.count(label) for label in labels) <= 2


def test_nonsense_and_blank_queries_are_safe(uk_library):
    assert uk_library.search([]) == []
    assert uk_library.search(["  "]) == []
    uk_library.search(['"; DROP TABLE passages; --', "NEAR(a b)", "*", "the of and"])
    assert uk_library.search(["fraud by false representation"])


def test_missing_index_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.library.build uk"):
        Library(countries()["uk"], folder=tmp_path)


@pytest.mark.parametrize("code", list(countries()))
def test_every_source_is_in_the_index(code):
    library = Library(countries()[code])
    indexed = {row[0] for row in library._db.execute("SELECT DISTINCT source_id FROM passages")}
    assert indexed == {source.id for source in countries()[code].sources}
    count = library._db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    assert count == library._vectors.ntotal
