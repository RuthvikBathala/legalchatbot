"""Does the search find the right law, and stay quiet when we don't have it?

    python -m evals.run [--with-model]

"Statute wording" is a good search phrase written by hand. "Plain question" is the
person's own words. The app is in between: a model rewrites each question first. Add
--with-model to measure that on the held-out set. It needs your API key, and costs one
short model call for each question.

There are two sets. The search settings were tuned on the first, so its numbers flatter
us. The second (heldout.json) was written afterwards, without looking at what the search
returned, and must never be used for tuning: it is the honest number.

Staying quiet is reported but has no bar. A stricter cutoff would hide real law, so
loosely related passages often get through, and the model has to say that they don't fit.

Exits with an error if quality drops below the bar, so CI can catch it.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.assistant.config import load_settings
from src.assistant.intake import run_intake
from src.assistant.llm import LLM, LLMError
from src.assistant.tracing import Trace
from src.library.search import Library
from src.library.sources import countries

HERE = Path(__file__).parent
CASES = json.loads((HERE / "retrieval.json").read_text(encoding="utf-8"))
HELD_OUT = json.loads((HERE / "heldout.json").read_text(encoding="utf-8"))
TOP = 8
# (set, wording): the share of questions whose section must be in the top 8
BARS = {("tuned", "statute"): 0.95, ("tuned", "plain"): 0.70, ("held out", "statute"): 0.95, ("held out", "plain"): 0.5}


def rank_of(case: dict, passages: list) -> int | None:
    for rank, passage in enumerate(passages, start=1):
        if passage.source.id == case["source"] and passage.number in case["sections"]:
            return rank
    return None


def with_model(llm: LLM, libraries: dict[str, Library]) -> list[int | None]:
    """The first search of the real app: the model writes the phrases."""

    def one(case: dict) -> int | None:
        library = libraries[case["country"]]
        intake = run_intake(llm, library.country, [{"role": "user", "content": case["q"]}], Trace())
        queries = intake.search_queries or intake.legal_questions or [case["q"]]
        return rank_of(case, library.search(queries, topics=intake.domains, limit=TOP))

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, HELD_OUT["covered"]))


def main(argv: list[str] | None = None) -> int:
    options = argparse.ArgumentParser(description="Measure the search.")
    options.add_argument("--with-model", action="store_true", help="also let the model write the search phrases")
    wanted = options.parse_args(argv)
    libraries = {code: Library(country) for code, country in countries().items()}
    ranks: dict[tuple[str, str], list[int | None]] = {key: [] for key in BARS}
    for name, cases in (("tuned", CASES["covered"]), ("held out", HELD_OUT["covered"])):
        for case in cases:
            library = libraries[case["country"]]
            statute = rank_of(case, library.search(case["queries"], limit=TOP))
            plain = rank_of(case, library.search([case["q"]], limit=TOP, own_words=True))
            ranks[name, "statute"].append(statute)
            ranks[name, "plain"].append(plain)
            if statute is None or plain is None:
                print(f"  {name:8} {case['country']:9} statute={statute or '-'} plain={plain or '-'}  {case['q']}")
    quiet = 0
    for case in CASES["not_covered"]:
        found = libraries[case["country"]].search(case["queries"], limit=TOP)
        quiet += not found
        if found:
            best = max(p.similarity for p in found)
            print(f"  {case['country']:9} should be quiet, best {best:.3f} {found[0].label}  {case['q']}")

    passed = True
    print(f"\n{'Right section found':28} {'top 1':>6} {'top 3':>6} {'top 8':>6} {'MRR':>6}   bar")
    if wanted.with_model:
        try:
            ranks["held out", "model"] = with_model(LLM(load_settings()), libraries)
        except LLMError as error:
            print(error)
            return 1
    for (name, wording), found in ranks.items():
        count = len(found)
        top = [sum(rank is not None and rank <= k for rank in found) / count for k in (1, 3, TOP)]
        mrr = sum(1 / rank for rank in found if rank) / count
        bar = BARS.get((name, wording), 0.0)
        ok = top[-1] >= bar
        passed = passed and ok
        label = f"{name}, {wording} ({count})"
        print(
            f"{label:28} {top[0]:6.2f} {top[1]:6.2f} {top[2]:6.2f} {mrr:6.2f}   {bar:.2f} {'ok' if ok else 'TOO LOW'}"
        )
    print(f"Nothing returned when we lack the law: {quiet}/{len(CASES['not_covered'])} (no bar)")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
