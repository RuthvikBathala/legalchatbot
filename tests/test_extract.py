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
        ("uk", "fraud_act_2006", "2", "Fraud by false representation", "dishonestly makes a false representation"),
        (
            "uk",
            "health_and_safety_at_work_act_1974",
            "3",
            "General duties of employers and self-employed",
            "conduct his undertaking",
        ),
        ("uk", "limitation_act_1980", "11", "personal injuries", "damages for negligence, nuisance or breach of duty"),
        (
            "uk",
            "offences_against_the_person_act_1861",
            "47",
            "Assault occasioning bodily harm",
            "assault occasioning actual bodily harm",
        ),
        (
            "uk",
            "youth_justice_and_criminal_evidence_act_1999",
            "16",
            "Witnesses eligible for assistance",
            "eligible for assistance",
        ),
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


def test_partly_repealed_sections_say_so():
    """Section 21 "no fault" evictions ended for most private tenants in 2026, but the words are still printed."""
    housing = load("uk", "housing_act_1988")
    assert "repealed for certain cases since 1.5.2026 by the Renters’ Rights Act 2025" in housing["21"].heading
    assert "repealed" not in housing["7"].heading


def test_text_an_act_inserts_elsewhere_is_not_its_own_section():
    renters = load("uk", "renters_rights_act_2025")
    assert "Terms of an assured tenancy are of no effect" in words(renters["1"])
    assert "4A" not in renters


@pytest.mark.parametrize(
    ("country", "source_id", "number", "place"),
    [
        ("canada", "canada_labour_code", "167", "Part III: Standard Hours, Wages, Vacations and Holidays"),
        ("canada", "canada_labour_code", "169", "Part III, Division I: Hours of Work"),
        ("canada", "canada_labour_code", "240", "Part III, Division XIV: Unjust Dismissal"),
        ("uk", "employment_rights_act_1996", "94", "Part X, Chapter I: Right not to be unfairly dismissed"),
        ("eu", "GDPR_2016_679", "17", "Chapter III, Section 3: Rectification and erasure"),
        ("india", "consumer_protection_act_2019", "69", "Chapter IV: Consumer disputer redressal commission"),
    ],
)
def test_a_section_knows_its_part(country, source_id, number, place):
    """ "This Division does not apply to managers" is no use without knowing what is in it."""
    assert load(country, source_id)[number].place == place


def test_a_schedule_is_in_no_part():
    act = load("uk", "employment_rights_act_1996")
    assert [s.place for n, s in act.items() if "Schedule" in n] == [""] * sum("Schedule" in n for n in act)


def test_short_uk_titles_get_context():
    assert load("uk", "employment_rights_act_1996")["98"].heading == "Right not to be unfairly dismissed: General"


@pytest.mark.parametrize(
    ("source_id", "last"),
    [("bharatiya_nyaya_sanhita_2023", 358), ("bharatiya_nagarik_suraksha_sanhita_2023", 531), ("pocso_act_2012", 46)],
)
def test_no_indian_section_is_lost(source_id, last):
    """A lost section gets quoted under the number of the one before it."""
    assert {str(n) for n in range(1, last + 1)} <= set(load("india", source_id))


def test_indian_footnote_marks_do_not_change_section_numbers():
    assert "Care to be taken by bailee" in load("india", "indian_contract_act_1872")["151"].heading


def test_indian_limitation_periods_are_in_the_schedule():
    limitation = load("india", "limitation_act_1963")
    assert list(limitation)[-1] == "Schedule"
    assert "money lent. Three years. When the loan is made" in words(limitation["Schedule"])


def test_longest_run_ignores_a_stray_number():
    starts = [(i, i, n, "") for i, n in enumerate(["1", "2", "31", "3", "4", "5", "5A", "6"])]
    assert [s[2] for s in ex._increasing(starts)] == ["1", "2", "3", "4", "5", "5A", "6"]


@pytest.mark.parametrize(
    ("country", "source_id", "headings"),
    [
        ("canada", "canada_labour_code", {"251.01": "Making of complaint", "251.1": None}),
        ("canada", "criminal_code", {"342.1": "Unauthorized use of computer", "718.2": "Other sentencing principles"}),
        ("usa", "usc42_ch1to6A_Secs1to300mm-64@119-31", {"300f": "Definitions", "300aa–1": None}),
        ("usa", "usc21@119-31", {"360c": "Classification of devices intended for human use", "360bbb–3": None}),
        ("australia", "C2025C00060VOL01", {"80.1A": "Definitions", "104.28A": "Interlocutory proceedings"}),
    ],
)
def test_no_section_is_lost_to_odd_numbering(country, source_id, headings, monkeypatch):
    """Each country squeezes in new sections its own way. One that seems out of order gets dropped, and its
    text then goes under the number of the one before it. That happened to 472 sections."""
    lost, real = set(), ex._increasing

    def spy(starts, *order):
        kept = real(starts, *order)
        lost.update({(n, title) for _, _, n, title in starts} - {(n, title) for _, _, n, title in kept})
        return kept

    monkeypatch.setattr(ex, "_increasing", spy)
    sections = load(country, source_id)
    for number, heading in headings.items():
        assert number in sections and heading in (None, sections[number].heading)
    printed_once = {n for n, title in lost if title and n not in sections and not title.startswith("See ")}
    assert printed_once == set()


def test_section_numbers_sort_like_a_lawyer_would():
    numbers = ["105A.1", "10", "9", "10A", "105.2", "11"]
    assert sorted(numbers, key=ex._number_key) == ["9", "10", "10A", "11", "105.2", "105A.1"]
    canadian = ["252", "251.11", "251.1", "251.01", "251", "251.101", "251.001"]
    assert sorted(canadian, key=ex._decimal_key) == [
        "251",
        "251.001",
        "251.01",
        "251.1",
        "251.101",
        "251.11",
        "252",
    ]
    assert sorted(["300aa–1", "300z", "300f", "300"], key=ex._us_key) == ["300", "300f", "300z", "300aa–1"]


def test_long_sections_are_split_but_nothing_is_lost():
    body = "\n".join(f"({n}) " + "The employer shall pay the employee. " * 12 for n in range(1, 12))
    chunks = ex._chunk(body, 0, lambda offset: 1)
    assert len(chunks) > 1
    assert all(len(text) <= ex.MAX_CHUNK_CHARS for _, text in chunks)
    joined = re.sub(r"\s+", "", "".join(text for _, text in chunks))
    assert joined == re.sub(r"\s+", "", body)
