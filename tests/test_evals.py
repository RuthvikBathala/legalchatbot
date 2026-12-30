"""The evaluation cases must point at law that is really in the library."""

import re

import pytest

from evals import live, run
from src.library.sources import countries


@pytest.mark.parametrize("case", live.CASES, ids=lambda case: case["q"][:40])
def test_live_cases_are_valid(case):
    ids = {source.id for source in countries()[case["country"]].sources}
    assert set(case.get("cites", [])) <= ids
    re.compile(case.get("says", ""))


def test_retrieval_cases_are_valid():
    for case in run.CASES["covered"]:
        assert case["source"] in {source.id for source in countries()[case["country"]].sources}


def test_live_check_needs_a_key(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert live.main() == 1
    assert "API key is missing" in capsys.readouterr().out
