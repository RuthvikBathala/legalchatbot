"""Step 3: write an answer from the sections that were found, and nothing else."""

from __future__ import annotations

from collections.abc import Iterator

from src.library.sources import Country

from .intake import Intake
from .llm import LLM, Message
from .prompts import load
from .retriever import Library, Passage


def find_law(library: Library, intake: Intake, last_message: str) -> list[Passage]:
    # The model's questions are often vague ("Is this an offence?") and would crowd out the right Act.
    if queries := intake.search_queries or intake.legal_questions:
        return library.search(queries, topics=intake.domains)
    return library.search([last_message[:300]], topics=intake.domains, own_words=True)


def format_sources(passages: list[Passage]) -> str:
    if not passages:
        return "SOURCES: none. Nothing in the library matches this question, so rule 4 applies."
    blocks = []
    for number, passage in enumerate(passages, start=1):
        status = "OUTDATED: " if passage.source.outdated else "text as of "
        heading = f" ({passage.heading})" if passage.heading else ""
        update = passage.source.update(passage.number)
        update = f"\nUPDATE: {update}" if update else ""
        blocks.append(f"[{number}] {passage.label}{heading}, {status}{passage.source.as_of}{update}\n{passage.text}")
    return "SOURCES:\n\n" + "\n\n".join(blocks)


def format_situation(intake: Intake) -> str:
    lines = [f"Summary: {intake.summary}"]
    if intake.region:
        lines.append(f"Place: {intake.region}")
    if intake.facts:
        lines.append("Facts given:\n" + "\n".join(f"- {fact}" for fact in intake.facts))
    if intake.legal_questions:
        lines.append("Questions to answer:\n" + "\n".join(f"- {question}" for question in intake.legal_questions))
    return "\n".join(lines)


def stream_answer(
    llm: LLM,
    country: Country,
    intake: Intake,
    passages: list[Passage],
    history: list[Message],
    follow_up: bool = False,
) -> Iterator[str]:
    """`history` is the visible conversation, ending with the person's latest message."""
    system = load("answer").format(country=country.name, scope=country.scope)
    system += "\n\n" + load("follow_up" if follow_up else "first_answer")
    request = f"SITUATION\n{format_situation(intake)}\n\n{format_sources(passages)}"
    return llm.stream(system, [*history, {"role": "user", "content": request}])
