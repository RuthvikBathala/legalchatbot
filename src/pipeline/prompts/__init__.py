"""Prompt texts, one Markdown file each."""

from functools import lru_cache
from pathlib import Path


@lru_cache
def load(name: str) -> str:
    return (Path(__file__).parent / f"{name}.md").read_text(encoding="utf-8").strip()
