"""The evaluation cases must point at law that is really in the library."""

import re
from functools import cache

import pytest
from conftest import FakeLLM, calls

from evals import live, run
from src.library.search import Library
from src.library.sources import countries

library = cache(lambda code: Library(countries()[code]))


@pytest.mark.parametrize("case", live.CASES, ids=lambda case: case["q"][:40])
def test_live_cases_are_valid(case):
    assert set(case) <= {"kind", "country", "q", "cites", "sections", "says", "never", "urgent", "not_legal"}
    country = countries()[case["country"]]
    laws = [country.source(source_id) for source_id in case.get("cites", [])]
    for number in case.get("sections", []):
        assert any(library(country.code).section(law, number) for law in laws), number
    re.compile(case.get("says", ""))
    re.compile(case.get("never", ""))


def test_retrieval_cases_are_valid():
    for case in [*run.CASES["covered"], *run.HELD_OUT["covered"]]:
        source = countries()[case["country"]].source(case["source"])
        assert any(library(case["country"]).section(source, number) for number in case["sections"]), case["q"]


def test_no_question_is_in_both_sets():
    """Tuning on a held-out question would make its number worthless."""
    tuned = {case["q"].lower() for case in run.CASES["covered"]}
    assert not tuned & {case["q"].lower() for case in run.HELD_OUT["covered"]}


def test_search_can_be_measured_with_the_models_own_phrases(monkeypatch):
    libraries = {code: library(code) for code in countries()}
    case = {"country": "uk", "q": "I was tricked", "source": "fraud_act_2006", "sections": ["2"]}
    monkeypatch.setattr(run, "HELD_OUT", {"covered": [case, {**case, "sections": ["999"]}]})
    assert run.with_model(FakeLLM(), libraries) == [1, None]


def test_the_live_check_tells_missed_law_from_unused_law():
    case = {"kind": "exception", "country": "uk", "q": "I was tricked", "cites": ["fraud_act_2006"], "sections": ["12"]}
    result = live.run(FakeLLM(), case)
    assert result.problems == ["needs section 12: never found"]
    read = calls(("read_section", {"law": "Fraud Act 2006", "section": "12", "part": 1}))
    assert live.run(FakeLLM(turns=[read]), case).problems == ["needs section 12: found but not used"]


def test_the_live_check_passes_a_good_answer_and_adds_up():
    case = {"kind": "core", "country": "uk", "q": "I was tricked", "cites": ["fraud_act_2006"], "never": "guaranteed"}
    result = live.run(FakeLLM(), case)
    assert not result.problems
    assert "core       1/1" in live.summary([(case, result)])
    assert "real quote: 1/1" in live.summary([(case, result)])
    assert live.run(FakeLLM(answer="A win is guaranteed [1]."), case).problems


def test_live_check_needs_a_key(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert live.main([]) == 1
    assert "API key is missing" in capsys.readouterr().out
