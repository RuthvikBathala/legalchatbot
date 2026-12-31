"""Settings, read from the environment (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Provider:
    """A service that runs models. All of them are spoken to through the OpenAI client."""

    name: str  # shown to visitors in the privacy note
    key: str  # the setting that holds its API key
    base_url: str | None = None  # None is OpenAI itself
    model: str = ""  # used when LLM_MODEL isn't set. Empty means the owner has to choose one
    fast_effort: str | None = None
    needs_key: bool = True


PROVIDERS = {
    "openai": Provider("OpenAI", "OPENAI_API_KEY", model="gpt-6-luna", fast_effort="low"),
    "gemini": Provider(
        "Google",
        "GEMINI_API_KEY",
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-3.5-flash-lite",
        fast_effort="low",
    ),
    "groq": Provider("Groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "openrouter": Provider("OpenRouter", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "ollama": Provider(
        "a model on this site's own server", "OLLAMA_API_KEY", "http://localhost:11434/v1", needs_key=False
    ),
}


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


def _provider() -> Provider:
    """The one named in LLM_PROVIDER, or else the first one there is a key for."""
    if wanted := _text("LLM_PROVIDER").lower():
        if wanted not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER is {wanted!r}. Use one of: {', '.join(PROVIDERS)}.")
        return PROVIDERS[wanted]
    return next((p for p in PROVIDERS.values() if _text(p.key)), PROVIDERS["openai"])


def load_settings() -> Settings:
    load_dotenv()
    provider = _provider()
    # OPENAI_BASE_URL points the OpenAI settings at any other compatible service.
    own_url = _text("OPENAI_BASE_URL") if provider is PROVIDERS["openai"] else ""
    base_url = own_url or provider.base_url
    # OpenAI's reasoning models only use tools while they reason through the Responses API.
    # Most compatible services speak Chat Completions.
    api = _text("LLM_API").lower()
    if api not in ("responses", "chat"):
        api = "chat" if base_url else "responses"
    model = _text("LLM_MODEL") or provider.model
    return Settings(
        api_key=_text(provider.key) or ("" if provider.needs_key else "none"),
        base_url=base_url,
        api=api,
        model=model,
        fast_model=_text("LLM_FAST_MODEL") or model,
        fallback_model=_text("LLM_FALLBACK_MODEL") or None,
        effort=_text("LLM_EFFORT") or None,
        fast_effort=_text("LLM_FAST_EFFORT") or (None if own_url else provider.fast_effort),
        provider=_text("LLM_PROVIDER_NAME") or provider.name,
        contact_email=_text("CONTACT_EMAIL"),
        max_research_steps=_number("MAX_RESEARCH_STEPS", 6),
        max_questions_per_session=_number("MAX_QUESTIONS_PER_SESSION", 15),
        max_questions_per_day=_number("MAX_QUESTIONS_PER_DAY", 300),
        max_input_chars=_number("MAX_INPUT_CHARS", 4000),
    )
