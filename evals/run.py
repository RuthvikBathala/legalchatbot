"""Does the search find the right law, and stay quiet when we don't have it?

    python -m evals.run

"Statute wording" is what the app sends, because the model rewrites each
question first. "Plain question" is the harder test: the person's own words.

There are two sets. The search settings were tuned on the first, so its numbers flatter
us. The second (heldout.json) was written afterwards, without looking at what the search
returned, and must never be used for tuning: it is the honest number.

Staying quiet is reported but has no bar. A stricter cutoff would hide real law, so
loosely related passages often get through, and the model has to say that they don't fit.

Exits with an error if quality drops below the bar, so CI can catch it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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


def main() -> int:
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
    for (name, wording), found in ranks.items():
        count = len(found)
        top = [sum(rank is not None and rank <= k for rank in found) / count for k in (1, 3, TOP)]
        mrr = sum(1 / rank for rank in found if rank) / count
        bar = BARS[name, wording]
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
