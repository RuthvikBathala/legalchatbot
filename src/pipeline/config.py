"""Settings, read from the environment (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_MODEL = "gpt-6-luna"


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str | None
    model: str
    provider: str
    contact_email: str
    max_questions_per_session: int
    max_questions_per_day: int
    max_input_chars: int


def _number(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, "") or default))
    except ValueError:
        return default


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        base_url=os.getenv("OPENAI_BASE_URL", "").strip() or None,
        model=os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL,
        provider=os.getenv("LLM_PROVIDER_NAME", "").strip() or "OpenAI",
        contact_email=os.getenv("CONTACT_EMAIL", "").strip(),
        max_questions_per_session=_number("MAX_QUESTIONS_PER_SESSION", 15),
        max_questions_per_day=_number("MAX_QUESTIONS_PER_DAY", 300),
        max_input_chars=_number("MAX_INPUT_CHARS", 4000),
    )
