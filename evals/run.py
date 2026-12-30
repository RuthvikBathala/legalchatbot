"""Does the search find the right law, and stay quiet when we don't have it?

    python -m evals.run

"Statute wording" is what the app sends, because the model rewrites each
question first. "Plain question" is the harder test: the person's own words.

Staying quiet is reported but has no bar. A stricter cutoff would hide real law, so
loosely related passages often get through, and the answer prompt has to say that they
don't fit. Read a few of those answers yourself when you change the prompt or the model.

Exits with an error if quality drops below the bar, so CI can catch it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.library.sources import countries
from src.pipeline.retriever import Library

CASES = json.loads((Path(__file__).parent / "retrieval.json").read_text(encoding="utf-8"))
TOP = 8
BAR_STATUTE, BAR_PLAIN = 0.95, 0.70


def rank_of(case: dict, passages: list) -> int | None:
    for rank, passage in enumerate(passages, start=1):
        if passage.source.id == case["source"] and passage.number in case["sections"]:
            return rank
    return None


def main() -> int:
    libraries = {code: Library(country) for code, country in countries().items()}
    statute = plain = quiet = 0
    for case in CASES["covered"]:
        library = libraries[case["country"]]
        statute_rank = rank_of(case, library.search(case["queries"], limit=TOP))
        plain_rank = rank_of(case, library.search([case["q"]], limit=TOP, own_words=True))
        statute += statute_rank is not None
        plain += plain_rank is not None
        if statute_rank is None or plain_rank is None:
            print(f"  {case['country']:9} statute={statute_rank or '-'} plain={plain_rank or '-'}  {case['q']}")
    for case in CASES["not_covered"]:
        found = libraries[case["country"]].search(case["queries"], limit=TOP)
        quiet += not found
        if found:
            best = max(p.similarity for p in found)
            print(f"  {case['country']:9} should be quiet, best {best:.3f} {found[0].label}  {case['q']}")

    covered, missing = len(CASES["covered"]), len(CASES["not_covered"])
    print(f"\nRight section in the top {TOP}, statute wording: {statute}/{covered}")
    print(f"Right section in the top {TOP}, plain question:  {plain}/{covered}")
    print(f"Nothing returned when we lack the law:          {quiet}/{missing} (no bar)")
    passed = statute >= BAR_STATUTE * covered and plain >= BAR_PLAIN * covered
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
