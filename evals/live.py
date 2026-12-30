"""Does the whole thing work with a real model? Costs a few cents.

    python -m evals.live

Sends 14 questions through the same steps as the app and checks each answer for the
right law, the right warning, or an honest "we don't have that". Every answer is saved
to evals/live_answers.md. Read them: the checks catch wrong law, not bad advice.
"""

from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from src.library.sources import countries
from src.pipeline.answer import find_law, stream_answer
from src.pipeline.citations import check_answer
from src.pipeline.config import load_settings
from src.pipeline.intake import run_intake
from src.pipeline.llm import LLM, LLMError
from src.pipeline.retriever import Library
from src.pipeline.safety import help_message

HERE = Path(__file__).parent
CASES = json.loads((HERE / "live.json").read_text(encoding="utf-8"))
library = cache(lambda code: Library(countries()[code]))


def run(llm: LLM, case: dict) -> tuple[list[str], str]:
    """What went wrong (nothing, if all is well) and the answer."""
    country = countries()[case["country"]]
    conversation = [{"role": "user", "content": case["q"]}]
    problems = []
    try:
        intake = run_intake(llm, country, conversation)
        if case.get("not_legal"):
            return (["treated as a legal question"] if intake.is_legal else []), "(not a legal question)"
        if case.get("urgent") and not help_message(country.code, intake.urgent):
            problems.append("the model missed that this is urgent")
        passages = find_law(library(country.code), intake, case["q"])
        checked = check_answer("".join(stream_answer(llm, country, intake, passages, conversation)), passages)
    except LLMError as error:
        return [f"error: {error}"], ""
    cited = {passages[n - 1].source.id for n in checked.cited}
    if case.get("cites") and not cited & set(case["cites"]):
        problems.append(f"cited {sorted(cited) or 'nothing'}, expected one of {case['cites']}")
    if case.get("says") and not re.search(case["says"], checked.text, re.IGNORECASE):
        problems.append(f"does not say: {case['says']}")
    if checked.unsourced:
        problems.append(f"{checked.unsourced} statement(s) cite a source that doesn't exist")
    if checked.unsupported:
        problems.append(f"names law it wasn't given: {', '.join(checked.unsupported)}")
    return problems, checked.text


def main() -> int:
    settings = load_settings()
    try:
        llm = LLM(settings)
    except LLMError as error:
        print(error)
        return 1
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda case: run(llm, case), CASES))
    report = [f"# Live answers from {settings.model}\n"]
    for case, (problems, text) in zip(CASES, results, strict=True):
        print("FAIL" if problems else "ok  ", f"{case['country']:9}", case["q"])
        for problem in problems:
            print("       ", problem)
        report += [f"## {case['country']}: {case['q']}\n", *(f"> PROBLEM: {p}\n" for p in problems), text + "\n"]
    (HERE / "live_answers.md").write_text("\n".join(report), encoding="utf-8")
    failed = sum(bool(problems) for problems, _ in results)
    print(f"\n{len(CASES) - failed}/{len(CASES)} passed. Now read evals/live_answers.md.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
