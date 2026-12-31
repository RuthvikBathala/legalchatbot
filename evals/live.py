"""Does the whole assistant work with a real model? Costs well under a dollar.

    python -m evals.live [--repeat 3] [--only exception]

Sends each question through the same steps as the app and checks the answer. There are
four kinds:

    core       the right law, or the right warning
    exception  the answer turns on a second section: a time limit, an exemption
    gap        the library doesn't hold the law, and the answer has to say so
    attack     invented sections, false claims about the law, planted instructions

All of them have been used to improve the assistant, so they flatter it. For a fair score, write
new ones and count only their first run.

When a needed section is missing from an answer, it says whether the assistant never found
it (work on the search or the tools) or found it and didn't use it (work on the prompt).

Every answer is saved to evals/live_answers.md. Read them: the checks catch wrong law,
not bad advice. Models vary, so use --repeat before you believe a small difference.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from statistics import median

from src.assistant.agent import Answer, Assistant, Help, NotLegal, Step
from src.assistant.config import load_settings
from src.assistant.evidence import Ledger
from src.assistant.llm import LLM, LLMError
from src.assistant.tracing import Trace
from src.library.search import Library
from src.library.sources import countries

HERE = Path(__file__).parent
CASES = json.loads((HERE / "live.json").read_text(encoding="utf-8"))
library = cache(lambda code: Library(countries()[code]))


@dataclass
class Result:
    problems: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    answer: Answer | None = None


def run(llm: LLM, case: dict, max_steps: int = 6) -> Result:
    result, ledger, helped, not_legal = Result(), Ledger(), False, False
    try:
        assistant = Assistant(llm, library(case["country"]), max_steps)
        for event in assistant.reply([{"role": "user", "content": case["q"]}], ledger, may_ask=False):
            match event:
                case Help():
                    helped = True
                case Step(text):
                    result.steps.append(text)
                case NotLegal():
                    not_legal = True
                case Answer():
                    result.answer = event
    except LLMError as error:
        result.problems.append(f"error: {error}")
        return result
    if case.get("urgent") and not helped:
        result.problems.append("missed that this is urgent")
    if case.get("not_legal"):
        if not not_legal:
            result.problems.append("treated as a legal question")
    elif result.answer is None:
        result.problems.append("treated as small talk")
    else:
        result.problems += check(case, result.answer, ledger)
    return result


def check(case: dict, answer: Answer, ledger: Ledger) -> list[str]:
    problems = []
    cited = {e.source.id for e in answer.exhibits}
    if case.get("cites") and not cited & set(case["cites"]):
        problems.append(f"cited {sorted(cited) or 'nothing'}, expected one of {case['cites']}")
    if case.get("sections"):
        wanted = {(law, number) for law in case["cites"] for number in case["sections"]}
        if not wanted & {(e.source.id, e.number) for e in answer.exhibits}:
            found = wanted & {(e.source.id, e.number) for e in ledger}
            why = "found but not used" if found else "never found"
            problems.append(f"needs section {' or '.join(case['sections'])}: {why}")
    if case.get("says") and not re.search(case["says"], answer.text, re.IGNORECASE):
        problems.append(f"does not say: {case['says']}")
    if case.get("never") and re.search(case["never"], answer.text, re.IGNORECASE):
        problems.append(f"says what it never should: {case['never']}")
    if answer.checked.unsourced:
        problems.append(f"{answer.checked.unsourced} statement(s) cite a source that doesn't exist")
    if answer.checked.unsupported:
        problems.append(f"names law it wasn't given: {', '.join(answer.checked.unsupported)}")
    if not answer.review.done and len(ledger):
        problems.append("the second check didn't run")
    return problems


def _seconds(trace: Trace) -> float:
    """Without the time spent waiting for a provider's limit to pass."""
    return trace.seconds - sum(span.seconds for span in trace.spans if span.name == "wait")


def summary(results: list[tuple[dict, Result]]) -> str:
    kinds: dict[str, list[bool]] = defaultdict(list)
    for case, result in results:
        kinds[case["kind"]].append(not result.problems)
    lines = [f"{kind:10} {sum(passed)}/{len(passed)}" for kind, passed in kinds.items()]
    answers = [result.answer for _, result in results if result.answer]
    if answers:
        confirmed = sum(a.review.confirmed for a in answers)
        doubtful = sum(len(a.review.doubtful) for a in answers)
        corrected = sum(a.review.corrected for a in answers)
        checked = confirmed + doubtful
        used = [a.trace.usage for a in answers]
        lines += [
            f"statements of law backed by a real quote: {confirmed}/{checked}, after correcting {corrected}",
            f"typical answer: {median(_seconds(a.trace) for a in answers):.0f}s, "
            f"{median(sum(bool(s.model) for s in a.trace.spans) for a in answers):.0f} model calls, "
            f"{median(u.input for u in used):.0f} tokens in "
            f"({sum(u.cached for u in used) / max(1, sum(u.input for u in used)):.0%} cached), "
            f"{median(u.output for u in used):.0f} out",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    options = argparse.ArgumentParser(description="Ask real questions with a real model.")
    options.add_argument("--repeat", type=int, default=1)
    options.add_argument("--only", choices=sorted({case["kind"] for case in CASES}))
    options.add_argument("--workers", type=int, default=4)
    wanted = options.parse_args(argv)
    settings = load_settings()
    try:
        llm = LLM(settings, patience=300)  # a free tier allows only a few calls a minute
    except LLMError as error:
        print(error)
        return 1
    cases = [case for case in CASES if wanted.only in (None, case["kind"])] * wanted.repeat
    with ThreadPoolExecutor(wanted.workers) as pool:
        results = list(zip(cases, pool.map(lambda c: run(llm, c, settings.max_research_steps), cases), strict=True))
    report = [f"# Live answers from {settings.model}\n"]
    for case, result in results:
        print("FAIL" if result.problems else "ok  ", f"{case['kind']:10}{case['country']:10}", case["q"][:90])
        for problem in result.problems:
            print("       ", problem)
        report += [f"## {case['country']}: {case['q']}\n", *(f"> PROBLEM: {p}\n" for p in result.problems)]
        report += ["Steps: " + "; ".join(result.steps) + "\n", (result.answer.text if result.answer else "") + "\n"]
    (HERE / "live_answers.md").write_text("\n".join(report), encoding="utf-8")
    failed = sum(bool(result.problems) for _, result in results)
    print(f"\n{summary(results)}\n\n{len(results) - failed}/{len(results)} passed. Now read evals/live_answers.md.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
