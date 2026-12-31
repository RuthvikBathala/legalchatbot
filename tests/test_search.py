"""Runs against the real index in index/."""

import json
from pathlib import Path

import pytest

from src.library.references import named_by, references
from src.library.search import Library
from src.library.sources import countries

EVAL = json.loads((Path(__file__).parents[1] / "evals/retrieval.json").read_text(encoding="utf-8"))


def test_finds_the_right_section(uk_library):
    found = uk_library.search(["fraud by false representation"], topics=["criminal_law"])
    assert found[0].label == "Fraud Act 2006, Section 2"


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


# Reading ---------------------------------------------------------------------


def linked(found) -> set[str]:
    return {law.label(number) for law, number, _ in found}


def test_search_can_be_kept_to_one_law(uk_library):
    act = uk_library.find_source("Limitation Act 1980")
    found = uk_library.search(["time limit", "section 2 Fraud Act 2006"], own_words=True, source=act)
    assert found and {p.source for p in found} == {act}


@pytest.mark.parametrize(
    ("code", "name", "short"),
    [
        ("uk", "Employment Rights Act 1996", "Employment Rights Act 1996"),
        ("uk", "the employment rights act", "Employment Rights Act 1996"),
        ("uk", "Companies Act 2006", None),
        ("usa", "18 USC", "18 U.S.C."),
        ("eu", "gdpr", "GDPR"),
    ],
)
def test_finds_a_law_by_name(code, name, short):
    source = Library(countries()[code]).find_source(name)
    assert (source and source.short) == short


@pytest.mark.parametrize("number", ["94", "s. 94", "Section 94(1)", "§ 94", " 94 "])
def test_opens_a_whole_section(uk_library, number):
    section = uk_library.section(uk_library.find_source("Employment Rights Act 1996"), number)
    assert section.label == "Employment Rights Act 1996, Section 94"
    assert "right not to be unfairly dismissed" in section.text


def test_a_section_that_does_not_exist(uk_library):
    assert uk_library.section(uk_library.find_source("Fraud Act 2006"), "999") is None


@pytest.mark.parametrize(
    ("code", "law", "number", "expected"),
    [
        ("uk", "Employment Rights Act 1996", "94", "Employment Rights Act 1996, Section 108"),  # qualifying period
        ("india", "Negotiable Instruments Act", "138", "Negotiable Instruments Act, 1881, Section 142"),  # time limit
        ("usa", "29 U.S.C.", "207", "29 U.S.C. § 213"),  # exemptions
        ("australia", "Criminal Code", "70.2", "Criminal Code (Cth), Section 70.3"),  # defence
    ],
)
def test_exceptions_in_other_sections_are_found(code, law, number, expected):
    library = Library(countries()[code])
    assert expected in linked(library.pointed_at_by(library.section(library.find_source(law), number)))


def test_references_out_of_a_section(uk_library):
    act = uk_library.find_source("Employment Rights Act 1996")
    found = linked(uk_library.points_to(uk_library.section(act, "111")))
    assert found and "Employment Rights Act 1996, Section 111" not in found


def test_canadian_subsections_count_as_references():
    """Canada writes "a complaint under subsection 251.01(1)" where others write "section 251.01(1)"."""
    library = Library(countries()["canada"])
    code = library.find_source("Canada Labour Code")
    assert "Canada Labour Code, Section 251.01" in linked(library.points_to(library.section(code, "251.1")))
    assert "Canada Labour Code, Section 251.05" in linked(library.pointed_at_by(library.section(code, "251.01"), 30))


def test_references_are_tied_to_the_right_law():
    usa = countries()["usa"]
    here = usa.source("usc29@119-31")
    text = "under section 1030 of title 18 and section 207 of this title, or sections 5(a) and 6 of this Act"
    found = [law.label(number) for law, number in references(text, here, usa.sources)]
    assert found == ["18 U.S.C. § 1030", "29 U.S.C. § 207", "29 U.S.C. § 5", "29 U.S.C. § 6"]


@pytest.mark.parametrize(
    ("country", "text", "named"),
    [
        ("uk", "Is s.21 Housing Act 1988 still law, or s21 of the Housing Act?", ["Housing Act 1988, Section 21"]),
        ("uk", "sections 2 and 900 of the Fraud Act", ["Fraud Act 2006, Section 2", "Fraud Act 2006, Section 900"]),
        ("eu", "art 17 GDPR lets me", ["GDPR, Article 17"]),
        ("uk", "I got a section 21 notice", []),  # which law isn't said
        ("uk", "section 5 of the Dangerous Dogs Act 1991", []),
        ("usa", "section 5 of my lease and Section 3 of The Agreement", []),
    ],
)
def test_sections_people_name(country, text, named):
    assert [law.label(number) for law, number in named_by(text, countries()[country].sources)] == named


def test_references_to_laws_we_lack_are_dropped():
    uk = countries()["uk"]
    here = uk.source("fraud_act_2006")
    assert list(references("section 5 of the Companies Act 2006", here, uk.sources)) == []


def test_finds_what_a_word_means(uk_library):
    found = uk_library.definitions("consumer", uk_library.find_source("Consumer Rights Act 2015"))
    assert found[0].label == "Consumer Rights Act 2015, Section 2"
    assert uk_library.definitions("flibbertigibbet") == []
    assert uk_library.definitions("  ") == []


def test_every_way_of_reading_a_section_says_which_part_it_is_in():
    canada = Library(countries()["canada"])
    code = canada.find_source("Canada Labour Code")
    place = "Part III, Division XIV: Unjust Dismissal"
    assert {p.place for p in canada.section(code, "240").passages} == {place}
    found = canada.search(["complaint for unjust dismissal"], source=code, limit=4)
    assert place in [p.place for p in found if p.number == "240"]


def test_a_single_word_is_found_inside_one_law():
    """Its meaning is close to nothing, so only the word search knows. This used to return nothing at all."""
    canada = Library(countries()["canada"])
    code = canada.find_source("Canada Labour Code")
    assert "167" in [p.number for p in canada.search(["manager"], source=code, limit=6)]
    assert canada.search(["zzqx"], source=code, limit=6) == []
