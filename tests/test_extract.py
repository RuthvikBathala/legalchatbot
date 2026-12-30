"""The library is only useful if section numbers and pages are right."""

import re

import pytest

from src.library import extract as ex
from src.library.sources import DATA_DIR, countries


def load(country: str, source_id: str) -> dict[str, ex.Section]:
    source = countries()[country].source(source_id)
    return {s.number: s for s in ex.extract(DATA_DIR / country / source.file, source.parser, source.pages)}


def words(section: ex.Section) -> str:
    return re.sub(r"\s+", " ", " ".join(text for _, text in section.chunks))


@pytest.mark.parametrize(
    ("country", "source_id", "number", "heading", "quote"),
    [
        ("uk", "data6", "2", "Fraud by false representation", "dishonestly makes a false representation"),
        ("uk", "data", "3", "General duties of employers and self-employed", "conduct his undertaking"),
        ("uk", "data1", "11", "personal injuries", "damages for negligence, nuisance or breach of duty"),
        ("uk", "data5", "47", "Assault occasioning bodily harm", "assault occasioning actual bodily harm"),
        ("uk", "data7", "16", "Witnesses eligible for assistance", "eligible for assistance"),
        ("canada", "constitution_act_1982", "10", "Arrest or detention", "retain and instruct counsel"),
        ("canada", "canadian_human_rights_act", "7", "Employment", "refuse to employ"),
        ("canada", "canada_labour_code", "240", "Complaint", "considers the dismissal to be unjust"),
        ("india", "information_technology_act_2000", "66C", "identity theft", "unique identification feature"),
        ("india", "bharatiya_nyaya_sanhita_2023", "303", "Theft", "dishonestly"),
        ("india", "real_estate_regulation_act_2016", "18", "Return of amount", "unable to give possession"),
        ("india", "pocso_act_2012", "7", "Sexual assault", "sexual assault"),
        ("eu", "GDPR_2016_679", "17", "Right to erasure", "without undue delay"),
        ("usa", "usc18A@119-31", "41", "Search and Seizure", "probable cause"),
    ],
)
def test_section_has_its_own_title_and_words(country, source_id, number, heading, quote):
    section = load(country, source_id)[number]
    assert heading.lower() in section.heading.lower()
    assert quote in words(section)


@pytest.mark.parametrize("source", [s.id for s in countries()["canada"].sources])
def test_canadian_text_is_english_only(source):
    """The French column must not leak in. Acts do print the French term in brackets after a definition."""
    for section in load("canada", source).values():
        if "Schedule" in section.number:  # lists of departments are printed in both languages
            continue
        text = re.sub(r"\([^()]*\)", "", words(section))
        assert not re.search(r"\b(?:présente|personne|loi|peut|être|une|dans|pour|aux|selon)\b", text), section.number


def test_us_amendment_history_is_left_out():
    text = " ".join(words(s) for s in load("usa", "usc18A@119-31").values())
    assert "Notes of Advisory Committee" not in text
    assert "NOTES OF ADVISORY COMMITTEE" not in text


def test_schedules_are_not_cited_as_the_last_section():
    pipeda = load("canada", "piped_act")
    assert "Accountability" in words(pipeda["Schedule 1"])
    assert "Accountability" not in words(pipeda["51"])


def test_longest_run_ignores_a_stray_number():
    starts = [(i, i, n, "") for i, n in enumerate(["1", "2", "31", "3", "4", "5", "5A", "6"])]
    assert [s[2] for s in ex._increasing(starts)] == ["1", "2", "3", "4", "5", "5A", "6"]


def test_section_numbers_sort_like_a_lawyer_would():
    numbers = ["105A.1", "10", "9", "10A", "105.2", "11"]
    assert sorted(numbers, key=ex._number_key) == ["9", "10", "10A", "11", "105.2", "105A.1"]


def test_long_sections_are_split_but_nothing_is_lost():
    body = "\n".join(f"({n}) " + "The employer shall pay the employee. " * 12 for n in range(1, 12))
    chunks = ex._chunk(body, 0, lambda offset: 1)
    assert len(chunks) > 1
    assert all(len(text) <= ex.MAX_CHUNK_CHARS for _, text in chunks)
    joined = re.sub(r"\s+", "", "".join(text for _, text in chunks))
    assert joined == re.sub(r"\s+", "", body)
