"""Turn what the person wrote into a structured, checked record."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.library.sources import Country

from .llm import LLM
from .prompts import load
from .tracing import Trace
from .wires import Message

DOMAINS = {
    "criminal_law": "Criminal law",
    "civil_law": "Civil disputes",
    "family_law": "Family law",
    "employment_law": "Employment",
    "accident_law": "Accidents and injury",
    "sexual_offense": "Sexual offences",
    "juvenile_law": "Children and young people",
    "property_law": "Housing and property",
    "consumer_law": "Consumer rights",
    "contract_law": "Contracts",
    "cyber_law": "Online and data",
    "public_services": "Public services",
}

URGENT = ("none", "danger", "abuse", "child", "self_harm")


class Intake(BaseModel):
    is_legal: bool = True
    summary: str = ""
    region: str | None = None
    other_country: str | None = None
    domains: list[str] = Field(default=[], json_schema_extra={"items": {"type": "string", "enum": list(DOMAINS)}})
    facts: list[str] = []
    legal_questions: list[str] = []
    search_queries: list[str] = []
    limit_queries: list[str] = []  # for what could take the right away: exclusions and time limits
    follow_up_questions: list[str] = []
    urgent: Literal["none", "danger", "abuse", "child", "self_harm"] = "none"

    @field_validator(
        "domains", "facts", "legal_questions", "search_queries", "limit_queries", "follow_up_questions", mode="before"
    )
    @classmethod
    def _clean_list(cls, value: object) -> list[str]:
        """Models sometimes send null, one string, or blanks. Accept all of them."""
        if value is None:
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        cleaned = [str(item).strip() for item in value if isinstance(item, (str, int, float)) and str(item).strip()]
        return list(dict.fromkeys(cleaned))

    @field_validator("domains")
    @classmethod
    def _known_domains(cls, value: list[str]) -> list[str]:
        return [item for item in value if item in DOMAINS][:3]

    @field_validator("legal_questions", "follow_up_questions")
    @classmethod
    def _at_most_four(cls, value: list[str]) -> list[str]:
        return value[:4]

    @field_validator("search_queries")
    @classmethod
    def _short_queries(cls, value: list[str]) -> list[str]:
        return [item[:200] for item in value[:6]]

    @field_validator("limit_queries")
    @classmethod
    def _few_limits(cls, value: list[str]) -> list[str]:
        return [item[:200] for item in value[:3]]

    @field_validator("summary", mode="before")
    @classmethod
    def _text(cls, value: object) -> str:
        return value.strip() if isinstance(value, str) else ""

    @field_validator("region", "other_country", mode="before")
    @classmethod
    def _optional_text(cls, value: object) -> str | None:
        text = value.strip() if isinstance(value, str) else ""
        return None if text.lower() in ("", "null", "none", "unknown", "n/a") else text

    @field_validator("urgent", mode="before")
    @classmethod
    def _known_urgency(cls, value: object) -> object:
        return value if value in URGENT else "none"


def run_intake(llm: LLM, country: Country, conversation: list[Message], trace: Trace) -> Intake:
    """Read the whole conversation each time, so later messages can correct earlier ones."""
    system = load("intake").format(
        country=country.name,
        sources="\n".join(f"- {s.title}" for s in country.sources),
        region_word=country.ask_region,
        domains=", ".join(DOMAINS),
    )
    return llm.parse(system, conversation, Intake, trace)
