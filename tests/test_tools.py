import json
from datetime import date

import pytest
from conftest import make_passage

from src.assistant.evidence import Ledger, show
from src.assistant.tools import TOOLS, Toolbox
from src.assistant.wires import ToolCall
from src.library.search import Library
from src.library.sources import countries


@pytest.fixture
def box(uk_library) -> Toolbox:
    return Toolbox(uk_library, Ledger(), today=date(2026, 12, 1))


def use(box: Toolbox, name: str, **arguments):
    return box.run(ToolCall("1", name, json.dumps(arguments)))


# The ledger -------------------------------------------------------------------


def test_a_section_keeps_one_number_however_it_was_found():
    ledger = Ledger()
    first = ledger.add(make_passage("2", "first part", id=10))
    ledger.add(make_passage("3", "other", id=20))
    again = ledger.add(make_passage("2", "third part", id=12))
    assert again is first and [e.n for e in ledger] == [1, 2]
    assert first.text == "first part\n[...]\nthird part"
    ledger.add(make_passage("2", "second part", id=11))
    assert ledger[1].text == "first part\nsecond part\nthird part"
    with pytest.raises(IndexError):
        ledger[0]


def test_sources_are_numbered_dated_and_carry_newer_changes():
    ledger = Ledger()
    fraud = ledger.add(make_passage())
    assert show(fraud).startswith(
        "[1] Fraud Act 2006, Section 2 (Fraud by false representation), text as of 30 December 2026"
    )
    dismissal = ledger.add(make_passage("108", "not less than two years", source_id="employment_rights_act_1996"))
    assert "UPDATE: Where the dismissal takes effect on or after 1 January 2027" in show(dismissal)
    assert "UPDATE" not in show(fraud)


# What the model is told about the tools ------------------------------------------


def test_the_model_can_only_name_laws_we_hold(box):
    specs = {spec.name: spec for spec in box.specs()}
    assert set(specs) == set(TOOLS)
    law = specs["read_section"].parameters["properties"]["law"]
    assert "Fraud Act 2006" in law["enum"]
    for spec in specs.values():  # what strict mode insists on
        assert spec.description and spec.parameters["additionalProperties"] is False
        assert spec.parameters["required"] == list(spec.parameters["properties"])


# Using them ---------------------------------------------------------------------


def test_search_numbers_what_it_finds(box):
    result = use(box, "search_law", query="fraud by false representation", law=None)
    assert result.text.startswith("[1] Fraud Act 2006, Section 2")
    assert result.label == "Searched the library for “fraud by false representation”"
    assert len(box.ledger) > 1


def test_search_in_one_law(box):
    use(box, "search_law", query="time limit for bringing a claim", law="Limitation Act 1980")
    assert {e.source.short for e in box.ledger} == {"Limitation Act 1980"}


def test_text_already_shown_is_not_sent_again(box):
    use(box, "read_section", law="Fraud Act 2006", section="2")
    result = use(box, "search_law", query="fraud by false representation", law="Fraud Act 2006")
    assert "[1] Fraud Act 2006, Section 2" in result.text
    assert "(text already shown above)" in result.text


def test_reading_a_section_shows_where_the_exceptions_are(box):
    result = use(box, "read_section", law="Employment Rights Act 1996", section="94", part=1)
    assert "right not to be unfairly dismissed" in result.text
    mentioned = result.text.split("Mentioned in:")[1]
    assert "Employment Rights Act 1996, Section 108: Qualifying period of employment" in mentioned


def test_long_sections_come_in_parts(box):
    first = use(box, "read_section", law="Housing Act 1988", section="Schedule 2")
    assert "This is part 1 of" in first.text
    second = use(box, "read_section", law="Housing Act 1988", section="Schedule 2", part=2)
    assert "This is part 2 of" in second.text
    assert len(box.ledger) == 1
    assert "has" in use(box, "read_section", law="Housing Act 1988", section="Schedule 2", part=99).text


def test_definitions(box):
    result = use(box, "find_definition", term="consumer", law="Consumer Rights Act 2015")
    assert result.text.startswith("[1] Consumer Rights Act 2015, Section 2")


@pytest.mark.parametrize(
    ("start", "amount", "unit", "end"),
    [
        ("2026-11-30", 3, "months", "Sunday 28 February 2027"),
        ("2026-11-20", 3, "months", "Saturday 20 February 2027"),
        ("2024-02-29", 1, "years", "Friday 28 February 2025"),
        ("2026-12-30", 30, "days", "Friday 29 January 2027"),
        ("2026-12-01", 2, "weeks", "Tuesday 15 December 2026 (14 days from now)"),
        ("2026-11-01", 1, "days", "Monday 2 November 2026 (29 days ago)"),
    ],
)
def test_deadlines(box, start, amount, unit, end):
    assert end in use(box, "calculate_deadline", start_date=start, amount=amount, unit=unit).text


def test_the_wording_of_the_law_decides_whether_the_first_day_counts(box):
    """Section 111 gives "six months beginning with" the last day. The model can't get this one wrong."""
    six_months = {"start_date": "2026-11-20", "amount": 6, "unit": "months"}
    assert "Thursday 20 May 2027" in use(box, "calculate_deadline", **six_months, first_day_counts=False).text
    assert "Wednesday 19 May 2027" in use(box, "calculate_deadline", **six_months, first_day_counts=True).text

    use(box, "read_section", law="Employment Rights Act 1996", section="111")
    again = Toolbox(box.library, box.ledger, box.today)
    result = use(again, "calculate_deadline", **six_months, first_day_counts=False)
    assert "Wednesday 19 May 2027" in result.text and "20 May" not in result.text
    assert "because Employment Rights Act 1996, Section 111 says" in result.text
    other = use(again, "calculate_deadline", start_date="2026-11-20", amount=5, unit="months", first_day_counts=False)
    assert "20 April 2027" in other.text and "no section you have read sets a limit of 5 months" in other.text
    assert [bool(deadline.law) for deadline in again.ledger.dates[-2:]] == [True, False]


@pytest.mark.parametrize(
    ("start", "amount", "unit", "last"),
    [
        ("2026-08-31", 6, "months", "28 February 2027"),  # there is no 31 February
        ("2026-11-29", 3, "months", "28 February 2027"),
        ("2026-11-28", 3, "months", "27 February 2027"),
        ("2027-03-01", 3, "months", "31 May 2027"),
        ("2028-02-29", 1, "years", "28 February 2029"),
        ("2026-12-01", 14, "days", "14 December 2026"),
    ],
)
def test_a_period_that_counts_its_first_day_ends_on_the_right_day(box, start, amount, unit, last):
    result = use(box, "calculate_deadline", start_date=start, amount=amount, unit=unit, first_day_counts=True)
    assert f" {last} (" in result.text


# When the model gets it wrong ------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "arguments", "says"),
    [
        ("sue_them", "{}", "no tool called sue_them"),
        ("search_law", "{not json", "valid JSON"),
        ("search_law", "[1]", "don't work"),
        ("search_law", "{}", "query"),
        ("search_law", '{"query": "tax", "law": "Finance Act 2020"}', "doesn't hold"),
        ("search_law", '{"query": "zzqx vfgh"}', "Nothing matches"),
        ("read_section", '{"law": "Fraud Act 2006", "section": "999"}', "has no section “999”"),
        ("find_definition", '{"term": "flibbertigibbet"}', "No definition found"),
        ("calculate_deadline", '{"start_date": "last week", "amount": 1, "unit": "days"}', "YYYY-MM-DD"),
        ("calculate_deadline", '{"start_date": "2026-01-01", "amount": 999999, "unit": "years"}', "isn't a date"),
        ("calculate_deadline", '{"start_date": "2026-01-01", "amount": 1, "unit": "fortnights"}', "unit"),
    ],
)
def test_mistakes_come_back_as_advice(box, name, arguments, says):
    result = box.run(ToolCall("1", name, arguments))
    assert says in result.text
    assert len(box.ledger) == 0


def test_the_same_call_twice_is_refused(box):
    use(box, "read_section", law="Fraud Act 2006", section="2")
    assert "already made this exact call" in use(box, "read_section", law="Fraud Act 2006", section="2", part=1).text


def test_sections_that_set_time_limits_are_pointed_out():
    """A complaint about a request under section 8 has to be made within six months, but that is in section 11."""
    canada = Library(countries()["canada"])
    act = canada.find_source("PIPEDA")
    toolbox = Toolbox(canada, Ledger())
    toolbox.present(list(canada.section(act, "8").passages))
    listed = toolbox.related(list(canada.section(act, "8").passages)).split("\n")
    assert "PIPEDA, Section 11" in listed[0] and "SETS A TIME LIMIT" in listed[0]


def test_a_period_starting_with_a_day_includes_it():
    """The Equality Act says "starting with the date of the act", where other Acts say "beginning with"."""
    uk = Library(countries()["uk"])
    toolbox = Toolbox(uk, Ledger(), date(2026, 12, 31))
    toolbox.present(list(uk.section(uk.find_source("Equality Act 2010"), "123").passages))
    arguments = json.dumps({"start_date": "2026-12-01", "amount": 6, "unit": "months"})
    assert "31 May 2027" in toolbox.run(ToolCall("a", "calculate_deadline", arguments)).text


def test_part_of_a_section_says_that_it_is_one():
    """The 30 days to complain about being fired for a safety report are at the end of "Judicial review"."""
    usa = Library(countries()["usa"])
    passages = usa.section(usa.country.source("usc29@119-31"), "660").passages
    toolbox = Toolbox(usa, Ledger())
    assert "Only part of the section" in toolbox.present(list(passages[:1]))
    assert "Only part of the section" not in toolbox.present(list(passages))
