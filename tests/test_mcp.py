"""Talks to the MCP server through the real client."""

import asyncio
import sys

import pytest

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters

from src import mcp_server
from src.library.sources import countries


def use(*requests, target=None):
    async def run():
        async with Client(target or mcp_server.server) as client:
            return await client.list_tools(), [await client.call_tool(name, args) for name, args in requests]

    listed, results = asyncio.run(run())
    return {tool.name: tool for tool in listed.tools}, [(r.is_error, r.content[0].text) for r in results]


def test_the_tools_are_described_and_only_read():
    tools, _ = use()
    assert set(tools) == {"list_laws", "search_law", "read_section", "find_definition", "calculate_deadline"}
    for tool in tools.values():
        assert tool.description and tool.annotations.read_only_hint
    assert tools["read_section"].input_schema["properties"]["country"]["enum"] == list(countries())


def test_looking_something_up():
    _, results = use(
        ("list_laws", {"country": "uk"}),
        ("search_law", {"country": "uk", "query": "fraud by false representation"}),
        ("read_section", {"country": "uk", "law": "Employment Rights Act 1996", "section": "94"}),
        ("find_definition", {"country": "uk", "term": "consumer", "law": "Consumer Rights Act 2015"}),
        ("calculate_deadline", {"start_date": "2026-11-30", "amount": 3, "unit": "months"}),
    )
    assert not any(failed for failed, _ in results)
    laws, search, section, definition, deadline = (text for _, text in results)
    assert "Fraud Act 2006" in laws
    assert "Fraud Act 2006, Section 2" in search and "https://www.legislation.gov.uk/" in search
    assert "Section 108: Qualifying period" in section
    assert "Consumer Rights Act 2015, Section 2" in definition
    assert "28 February 2027" in deadline and "Official text" not in deadline


def test_the_same_question_can_be_asked_twice():
    question = ("read_section", {"country": "uk", "law": "Fraud Act 2006", "section": "2"})
    _, (first, second) = use(question, question)
    assert first == second


def test_mistakes_are_reported_as_errors():
    _, results = use(
        ("read_section", {"country": "uk", "law": "Fraud Act 2006", "section": "999"}),
        ("search_law", {"country": "france", "query": "fraude"}),
    )
    assert results[0][0] and "has no section" in results[0][1]
    assert results[1][0]


def test_it_starts_as_a_program():
    program = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"])
    _, [(failed, text)] = use(("list_laws", {"country": "eu"}), target=program)
    assert not failed and "GDPR" in text
