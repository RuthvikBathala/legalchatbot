from dataclasses import replace
from datetime import date

import pytest
from conftest import FakeLLM, make_passage

from src.library.sources import countries
from src.pipeline.answer import format_sources, stream_answer
from src.pipeline.config import load_settings
from src.pipeline.intake import Intake, run_intake
from src.pipeline.limits import DailyLimit
from src.pipeline.llm import LLM, LLMError, _parse_object
from src.pipeline.safety import HELP, help_message, spot_urgency

UK = countries()["uk"]
SAY = [{"role": "user", "content": "Someone tricked me"}]


# Intake --------------------------------------------------------------------


def test_intake_tolerates_messy_model_output():
    intake = Intake.model_validate(
        {
            "domains": ["criminal_law", "made_up_law", "criminal_law"],
            "facts": None,
            "legal_questions": "Is it fraud?",
            "search_queries": ["  ", "fraud", {"bad": 1}],
            "region": "null",
            "urgent": "maybe",
            "summary": None,
        }
    )
    assert intake.domains == ["criminal_law"]
    assert intake.facts == []
    assert intake.legal_questions == ["Is it fraud?"]
    assert intake.search_queries == ["fraud"]
    assert intake.region is None
    assert intake.urgent == "none"


def test_intake_prompt_names_the_country_and_its_sources():
    llm = FakeLLM()
    run_intake(llm, UK, SAY)
    system, messages = llm.json_calls[0]
    assert "United Kingdom" in system
    assert "Fraud Act 2006" in system
    assert "{" not in system
    assert messages == SAY


# Answer --------------------------------------------------------------------


def test_changes_newer_than_the_printed_text_reach_the_model():
    dismissal = make_passage("108", "not less than two years", source_id="employment_rights_act_1996")
    assert "UPDATE: Where the dismissal takes effect on or after 1 January 2027" in format_sources([dismissal])
    assert "UPDATE" not in format_sources([make_passage("13", "deductions", source_id="employment_rights_act_1996")])


def test_sources_are_numbered_dated_and_flagged_when_old():
    new = make_passage(source_id="sexual_offences_act_2003")
    old = replace(new, source=replace(new.source, outdated=True))
    text = format_sources([make_passage(), old])
    assert "[1] Fraud Act 2006, Section 2 (Fraud by false representation), text as of 30 December 2026" in text
    assert "[2] Sexual Offences Act 2003, Section 2" in text
    assert "OUTDATED" in text.split("[2]")[1]


def test_answer_says_when_there_are_no_sources():
    llm = FakeLLM()
    list(stream_answer(llm, UK, Intake(summary="x"), [], SAY))
    assert "SOURCES: none" in llm.stream_calls[0][1][-1]["content"]


def test_follow_up_uses_the_short_format():
    llm = FakeLLM()
    list(stream_answer(llm, UK, Intake(), [], SAY, follow_up=True))
    system = llm.stream_calls[0][0]
    assert "follow-up question" in system
    assert "### Short answer" not in system


# Model wrapper --------------------------------------------------------------


def test_missing_key_is_explained():
    with pytest.raises(LLMError, match="API key is missing"):
        LLM(replace(load_settings(), api_key=""))


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', '  {"a": 1}  '])
def test_json_is_read_with_or_without_fences(text):
    assert _parse_object(text) == {"a": 1}


def test_json_must_be_an_object():
    with pytest.raises(ValueError):
        _parse_object("[1, 2]")


# Safety ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("My husband beats me", "abuse"),
        ("I was raped last year", "abuse"),
        ("I want to die", "self_harm"),
        ("He is trying to kill me", "danger"),
        ("My builder is late with my flat", "none"),
        ("The rapeseed contract was broken", "none"),
        ("I want to end my lease", "none"),
        ("My child is being hurt by his father", "child"),
        ("My daughter is being abused at school", "child"),
        ("Someone is touching my son", "child"),
        ("A teacher hits my kid", "child"),
        ("My 6 year old came home with bruises from nursery", "child"),
        ("He threatened to kill my daughter", "danger"),
        ("My daughter says a man has threatened her", "child"),
        ("A neighbour keeps threatening my son", "child"),
        ("He sent threats to my kids", "child"),
        ("My ex said he will kill the children", "child"),
        ("Someone wants to harm my baby", "child"),
        ("My son plans to kill himself", "self_harm"),
        ("My daughter wants to hurt herself", "self_harm"),
        ("How do I get custody of my son?", "none"),
        ("I want to keep in touch with my children after the divorce", "none"),
        ("My ex stopped paying child support", "none"),
    ],
)
def test_urgent_words(text, kind):
    assert spot_urgency(text) == kind


@pytest.mark.parametrize("code", list(HELP))
def test_help_always_starts_with_the_emergency_number(code):
    for kind in ("danger", "abuse", "child", "self_harm"):
        assert HELP[code].emergency in help_message(code, kind).splitlines()[0]
    assert help_message(code, "none") is None
    assert HELP[code].child in help_message(code, "child")


# Limits and settings ---------------------------------------------------------


def test_daily_limit_resets_at_midnight():
    day = [date(2026, 1, 1)]
    limit = DailyLimit(2, today=lambda: day[0])
    assert [limit.take() for _ in range(3)] == [True, True, False]
    day[0] = date(2026, 1, 2)
    assert limit.take()


def test_bad_numbers_in_settings_fall_back(monkeypatch):
    monkeypatch.setenv("MAX_QUESTIONS_PER_DAY", "lots")
    monkeypatch.setenv("MAX_INPUT_CHARS", "-5")
    settings = load_settings()
    assert settings.max_questions_per_day == 300
    assert settings.max_input_chars == 1
