"""Drives the real page with a fake model."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import FakeLLM, calls
from streamlit.testing.v1 import AppTest

from src.assistant import llm as llm_module
from src.assistant.llm import LLMError

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def open_page(monkeypatch):
    def start(llm: FakeLLM, country: str = "uk", **env) -> AppTest:
        for name, value in ({"OPENAI_API_KEY": "test"} | env).items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(llm_module, "LLM", lambda settings: llm)
        import streamlit as st

        st.cache_resource.clear()
        page = AppTest.from_file(APP, default_timeout=60).run()
        page.selectbox(key="country_choice").set_value(country).run()
        return page

    return start


def agree(page: AppTest) -> AppTest:
    return page.checkbox(key="agreed").check().run()


def ask(page: AppTest, text: str) -> AppTest:
    return page.chat_input[0].set_value(text).run()


def words(page: AppTest) -> str:
    return "\n".join(str(item.value) for item in page.markdown)


def html(page: AppTest) -> str:
    return "\n".join(str(item.proto.body) for item in page.get("html"))


def test_nothing_can_be_sent_before_the_notice_is_accepted(open_page):
    page = open_page(FakeLLM())
    assert page.chat_input[0].disabled
    assert all(button.disabled for button in page.main.button)
    agree(page)
    assert not page.chat_input[0].disabled
    assert not page.exception


def test_question_then_answer_with_the_law_quoted(open_page):
    llm = FakeLLM(
        intake={"follow_up_questions": ["When did it happen?"]},
        turns=[calls(("read_section", {"law": "Fraud Act 2006", "section": "2", "part": 1}))],
    )
    page = ask(agree(open_page(llm)), "Someone tricked me into sending money")
    assert "When did it happen?" in words(page)
    assert not llm.streamed

    ask(page, "Last week")
    assert "You may have a claim [1]." in words(page)
    assert "**[1] Fraud Act 2006, Section" in words(page)
    assert "1 statement was matched to the exact words of the law" in words(page)
    assert "- Read Fraud Act 2006, Section 2" in words(page)
    assert "<mark" in html(page)
    assert not page.exception and not page.error and not page.warning


def test_what_the_check_could_not_back_is_flagged(open_page):
    doubt = {"checks": [{"id": 1, "verdict": "unsupported", "problem": "Nothing says so."}]}
    page = ask(agree(open_page(FakeLLM(checks=[doubt, doubt]))), "I was tricked")
    assert "You may have a claim [1] (not confirmed)." in words(page)
    assert "could not be matched" in page.warning[0].value


def test_a_check_that_fails_to_run_is_admitted(open_page):
    page = ask(agree(open_page(FakeLLM(checks=[LLMError("busy")]))), "I was tricked")
    assert "You may have a claim [1]." in words(page)
    assert "couldn't run" in page.warning[0].value


def test_only_one_round_of_questions(open_page):
    llm = FakeLLM(intake={"follow_up_questions": ["And then?"]})
    page = ask(ask(agree(open_page(llm)), "I was tricked"), "Last week")
    assert len(llm.streamed) == 1
    assert page.session_state.stage == "answered"


def test_questions_can_be_skipped(open_page):
    llm = FakeLLM(intake={"follow_up_questions": ["When?"]})
    page = ask(agree(open_page(llm)), "I was tricked")
    next(b for b in page.main.button if b.label == "Skip and answer now").click().run()
    assert page.session_state.stage == "answered"


def test_the_conversation_goes_on_after_the_answer(open_page):
    """The old version ignored everything typed after its first answer."""
    llm = FakeLLM()
    page = ask(ask(agree(open_page(llm)), "I was tricked"), "How long do I have?")
    assert len(llm.streamed) == 2
    log = llm.streamed[1]["log"]
    assert "follow-up question" in log[-1]["content"]
    assert any("How long do I have?" in m["content"] for m in log)
    assert not page.exception


def test_an_invented_section_is_flagged(open_page):
    llm = FakeLLM(answer="Section 999 gives you compensation [1].")
    page = ask(agree(open_page(llm)), "I was tricked")
    assert "Section 999" in page.warning[0].value


def test_an_answer_without_sources_says_so(open_page):
    llm = FakeLLM(answer="The library has no law on this.")
    page = ask(agree(open_page(llm)), "I was tricked")
    assert "general background only" in page.info[0].value


def test_a_vague_legal_question_does_not_crowd_out_the_right_act(open_page):
    queries = {
        "search_queries": ["section 21 notice assured shorthold tenancy"],
        "legal_questions": ["Is this an offence?"],
    }
    llm = FakeLLM(intake=queries)
    page = ask(agree(open_page(llm)), "My landlord wants me out")
    assert "[1] Housing Act 1988" in words(page)


def test_areas_the_library_lacks_are_announced(open_page):
    llm = FakeLLM(intake={"domains": ["family_law"], "search_queries": ["divorce"]})
    page = ask(agree(open_page(llm, "usa")), "I want a divorce")
    assert "The library has no US federal law on family law yet" in words(page)


def test_a_failure_can_be_retried_without_retyping(open_page):
    llm = FakeLLM(error=LLMError("The assistant is busy."))
    page = ask(agree(open_page(llm)), "I was tricked")
    assert "busy" in page.warning[-1].value
    llm.error = None
    next(b for b in page.main.button if b.label == "Try again").click().run()
    assert page.session_state.stage == "answered"
    assert not page.warning


def test_help_is_shown_even_when_the_model_is_down(open_page):
    llm = FakeLLM(error=LLMError("The assistant is busy."))
    page = ask(agree(open_page(llm)), "My husband beats me")
    assert "999" in page.error[0].value


def test_small_talk_is_turned_away(open_page):
    llm = FakeLLM(intake={"is_legal": False})
    page = ask(agree(open_page(llm)), "hello")
    assert "Tell me about a legal problem" in words(page)
    assert page.session_state.stage == "start"


def test_session_limit(open_page):
    page = ask(ask(agree(open_page(FakeLLM(), MAX_QUESTIONS_PER_SESSION="1")), "I was tricked"), "And?")
    assert "limit for one conversation" in page.warning[-1].value


def test_daily_limit(open_page):
    page = ask(ask(agree(open_page(FakeLLM(), MAX_QUESTIONS_PER_DAY="1")), "I was tricked"), "And?")
    assert "come back tomorrow" in page.warning[-1].value


def test_start_over_clears_everything(open_page):
    page = ask(agree(open_page(FakeLLM())), "I was tricked")
    next(b for b in page.main.button if b.label == "Start over").click().run()
    assert page.session_state.messages == []
    assert "tricked" not in words(page)


def test_missing_key_is_explained_before_anyone_types(open_page, monkeypatch):
    page = open_page(FakeLLM())
    monkeypatch.undo()
    monkeypatch.setenv("OPENAI_API_KEY", "")
    page = agree(page.run())
    assert "API key is missing" in page.warning[0].value
    assert page.chat_input[0].disabled
    assert all(button.disabled for button in page.main.button)


def test_a_statement_with_an_invented_source_is_flagged(open_page):
    llm = FakeLLM(answer="This may be fraud [1]. You must claim within 14 days [99].")
    page = ask(agree(open_page(llm)), "I was tricked")
    assert "You must claim within 14 days (no source)." in words(page)
    assert any("doesn't exist" in warning.value for warning in page.warning)


def test_child_help_shows_even_when_the_model_is_down(open_page):
    llm = FakeLLM(error=LLMError("The assistant is busy."))
    page = ask(agree(open_page(llm)), "My child is being hurt by his father")
    assert any("0808 800 5000" in error.value for error in page.error)
