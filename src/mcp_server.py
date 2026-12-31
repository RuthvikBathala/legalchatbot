"""The law library as an MCP server, so that Claude, ChatGPT, an editor or any other
MCP client can look up the law with the same tools the app uses.

    pip install "mcp>=2"
    python -m src.mcp_server

It talks over standard input and output, needs no API key and only reads.
"""

from __future__ import annotations

import inspect
import json
from functools import cache
from typing import Annotated, Any, Literal

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from src.assistant.evidence import Ledger
from src.assistant.tools import CalculateDeadline, FindDefinition, ReadSection, SearchLaw, Toolbox
from src.assistant.wires import ToolCall
from src.library.search import Library
from src.library.sources import countries

INSTRUCTIONS = """Statutes of six jurisdictions, quoted from official copies. Call list_laws first: much is not
covered, above all state and provincial law. Text ages, so give its date and its official link when you quote it.
Before you rely on a section, open it with read_section and look at the sections that mention it: exceptions, time
limits and penalties are often there. This is general information, not legal advice."""

CountryCode = Annotated[
    Literal["usa", "uk", "canada", "australia", "india", "eu"], Field(description="Whose law to look in.")
]
OneLaw = Annotated[str | None, Field(description="Only this law, by the name list_laws gives. Leave out for all.")]

server = MCPServer("legalchatbot", title="Law library", instructions=INSTRUCTIONS)
ledger = Ledger()  # one numbering for as long as the server runs, which is one client
library = cache(lambda code: Library(countries()[code]))


def _tool(shape: type[BaseModel] | None = None):
    """Register a tool, described in the same words the app's own model gets."""
    return server.tool(
        description=inspect.cleandoc(shape.__doc__) if shape else None,
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
        structured_output=False,
    )


def _run(country: str, name: str, **arguments: Any) -> str:
    box = Toolbox(library(country), ledger)
    result = box.run(ToolCall("", name, json.dumps(arguments)))
    if not result.ok:
        raise ToolError(result.text)
    shown = [e for e in ledger if any((e.source.id, part) in box.shown for part in e.parts)]
    if not shown:
        return result.text
    links = "\n".join(f"[{e.n}] {e.source.link(e.number)}" for e in shown)
    return f"{result.text}\n\nOfficial text:\n{links}"


@_tool()
def list_laws(country: CountryCode) -> str:
    """What the library holds for one country, how recent each text is, and what is missing."""
    chosen = countries()[country]
    rows = "\n".join(f"- {s.short}: {s.title}, as of {s.as_of}. {s.url}" for s in chosen.sources)
    return f"{chosen.name}. {chosen.scope}\n\n{rows}"


@_tool(SearchLaw)
def search_law(country: CountryCode, query: str, law: OneLaw = None) -> str:
    return _run(country, "search_law", query=query, law=law)


@_tool(ReadSection)
def read_section(country: CountryCode, law: str, section: str, part: int = 1) -> str:
    return _run(country, "read_section", law=law, section=section, part=part)


@_tool(FindDefinition)
def find_definition(country: CountryCode, term: str, law: OneLaw = None) -> str:
    return _run(country, "find_definition", term=term, law=law)


@_tool(CalculateDeadline)
def calculate_deadline(
    start_date: str, amount: int, unit: Literal["days", "weeks", "months", "years"], first_day_counts: bool = False
) -> str:
    # The dates are the same everywhere, but a toolbox belongs to a library.
    return _run(
        "uk", "calculate_deadline", start_date=start_date, amount=amount, unit=unit, first_day_counts=first_day_counts
    )


if __name__ == "__main__":
    server.run()
