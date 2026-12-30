"""A thin wrapper around any OpenAI-compatible chat API.

Every failure becomes an LLMError whose message is safe to show to a visitor.
What people type is never logged.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator

import openai

from .config import Settings

log = logging.getLogger("legalchatbot")

Message = dict[str, str]


class LLMError(Exception):
    """Something went wrong with the model. str(error) is written for visitors."""


class LLM:
    def __init__(self, settings: Settings, client: openai.OpenAI | None = None):
        if not settings.api_key and client is None:
            raise LLMError("The assistant isn't set up yet: its API key is missing.")
        self.model = settings.model
        self.client = client or openai.OpenAI(
            api_key=settings.api_key, base_url=settings.base_url, timeout=60, max_retries=2
        )

    def json(self, system: str, messages: list[Message]) -> dict:
        """Ask for a JSON object. Retries once if the reply isn't valid JSON."""
        for attempt in range(2):
            text = self._complete(system, messages)
            try:
                return _parse_object(text)
            except ValueError:
                log.warning("model returned invalid JSON (attempt %d)", attempt + 1)
        raise LLMError("The assistant couldn't make sense of that. Please try again or reword it.")

    def stream(self, system: str, messages: list[Message]) -> Iterator[str]:
        """Yield the reply as it is written."""
        got_text = False
        try:
            events = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *messages],
                max_completion_tokens=6000,
                stream=True,
            )
            for event in events:
                if event.choices and event.choices[0].delta.content:
                    got_text = True
                    yield event.choices[0].delta.content
        except openai.OpenAIError as error:
            raise _explain(error) from error
        if not got_text:
            raise LLMError("The assistant returned an empty answer. Please try again.")

    def _complete(self, system: str, messages: list[Message]) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *messages],
                max_completion_tokens=4000,
                response_format={"type": "json_object"},
            )
        except openai.OpenAIError as error:
            raise _explain(error) from error
        return (response.choices[0].message.content or "") if response.choices else ""


def _parse_object(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _explain(error: openai.OpenAIError) -> LLMError:
    log.error("model call failed: %s", type(error).__name__)
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return LLMError("The assistant's API key was refused. The site owner needs to fix this.")
    if isinstance(error, openai.NotFoundError):
        return LLMError("The configured AI model isn't available. The site owner needs to fix this.")
    if isinstance(error, openai.RateLimitError):
        return LLMError("The assistant is busy or has reached its usage limit. Please try again in a few minutes.")
    if isinstance(error, (openai.APITimeoutError, openai.APIConnectionError)):
        return LLMError("The assistant couldn't be reached. Check your connection and try again.")
    return LLMError("Something went wrong while writing the answer. Please try again.")
