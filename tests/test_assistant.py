from dataclasses import replace
from datetime import date

import pytest
from conftest import FakeLLM

from src.assistant.config import PROVIDERS, load_settings
from src.assistant.intake import Intake, run_intake
from src.assistant.limits import DailyLimit
from src.assistant.llm import LLM, LLMError, _parse_object
from src.assistant.safety import HELP, help_message, spot_urgency
from src.assistant.tracing import Trace
from src.library.sources import countries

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
    run_intake(llm, UK, SAY, Trace())
    _, system, messages = llm.parsed[0]
    assert "United Kingdom" in system
    assert "Fraud Act 2006" in system
    assert "{" not in system
    assert messages == SAY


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


def test_the_right_api_is_chosen(monkeypatch):
    for name in ("OPENAI_BASE_URL", "LLM_API"):
        monkeypatch.setenv(name, "")
    assert (load_settings().api, load_settings().fast_effort) == ("responses", "low")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    assert (load_settings().api, load_settings().fast_effort) == ("chat", None)
    monkeypatch.setenv("LLM_API", "Responses")
    assert load_settings().api == "responses"


def test_the_key_you_have_decides_the_provider(monkeypatch):
    assert load_settings().provider == "OpenAI"
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    settings = load_settings()
    assert (settings.provider, settings.api_key, settings.api) == ("Google", "g", "chat")
    assert "googleapis.com" in settings.base_url and settings.model.startswith("gemini")
    monkeypatch.setenv("GROQ_API_KEY", "q")
    monkeypatch.setenv("LLM_PROVIDER", "Groq")
    assert (load_settings().provider, load_settings().api_key) == ("Groq", "q")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.com/v1")  # belongs to the OpenAI settings
    assert load_settings().base_url == PROVIDERS["groq"].base_url


def test_a_provider_that_is_not_set_up_right_says_so(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    with pytest.raises(LLMError, match="API key is missing"):
        LLM(load_settings())
    monkeypatch.setenv("GROQ_API_KEY", "q")
    with pytest.raises(LLMError, match="LLM_MODEL"):
        LLM(load_settings())
    monkeypatch.setenv("LLM_PROVIDER", "gorq")
    with pytest.raises(ValueError, match="openai, gemini, groq"):
        load_settings()


def test_a_local_model_needs_no_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "qwen")
    assert LLM(load_settings()).settings.base_url.startswith("http://localhost")


def test_one_model_does_everything_unless_told_otherwise(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "big")
    monkeypatch.setenv("LLM_FAST_MODEL", "")
    assert load_settings().fast_model == "big"
    monkeypatch.setenv("LLM_FAST_MODEL", "small")
    assert load_settings().fast_model == "small"
