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
    api: str  # "responses" or "chat"
    model: str
    fast_model: str  # reads the question and checks the answer
    fallback_model: str | None  # tried when the first model is down or over its limit
    effort: str | None
    fast_effort: str | None
    provider: str
    contact_email: str
    max_research_steps: int
    max_questions_per_session: int
    max_questions_per_day: int
    max_input_chars: int


def _number(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, "") or default))
    except ValueError:
        return default


def _text(name: str) -> str:
    return os.getenv(name, "").strip()


def load_settings() -> Settings:
    load_dotenv()
    base_url = _text("OPENAI_BASE_URL") or None
    # OpenAI's reasoning models only use tools while they reason through the Responses API.
    # Most compatible services speak Chat Completions.
    api = _text("LLM_API").lower()
    if api not in ("responses", "chat"):
        api = "chat" if base_url else "responses"
    model = _text("LLM_MODEL") or DEFAULT_MODEL
    return Settings(
        api_key=_text("OPENAI_API_KEY"),
        base_url=base_url,
        api=api,
        model=model,
        fast_model=_text("LLM_FAST_MODEL") or model,
        fallback_model=_text("LLM_FALLBACK_MODEL") or None,
        effort=_text("LLM_EFFORT") or None,
        fast_effort=_text("LLM_FAST_EFFORT") or (None if base_url else "low"),
        provider=_text("LLM_PROVIDER_NAME") or "OpenAI",
        contact_email=_text("CONTACT_EMAIL"),
        max_research_steps=_number("MAX_RESEARCH_STEPS", 6),
        max_questions_per_session=_number("MAX_QUESTIONS_PER_SESSION", 15),
        max_questions_per_day=_number("MAX_QUESTIONS_PER_DAY", 300),
        max_input_chars=_number("MAX_INPUT_CHARS", 4000),
    )
