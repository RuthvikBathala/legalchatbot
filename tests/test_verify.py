import pytest
from conftest import FakeLLM, ledger_of, make_passage

from src.assistant.llm import LLMError
from src.assistant.tracing import Trace
from src.assistant.verify import Checks, Fixes, find_quote, put_back, review, split_statements

LAW = "A person commits an offence if he dishonestly makes a false representation, and intends to make a gain."
LEDGER = ledger_of(make_passage("2", LAW), make_passage("7", "A claim must be brought within six years."))


def check(id, verdict="supported", source=1, quote="dishonestly makes a false representation", problem=None):
    return {"id": id, "verdict": verdict, "source": source, "quote": quote, "problem": problem}


def run(answer, checks=(), fixes=(), ledger=LEDGER):
    llm = FakeLLM(checks=[{"checks": c} for c in checks], fixes=[{"fixes": f} for f in fixes])
    return review(llm, answer, ledger, Trace()), llm


# Splitting -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        (
            "Lying for gain is fraud [1]. You have six years [2].",
            ["Lying for gain is fraud [1].", "You have six years [2]."],
        ),
        ("### Short answer\n\n- **Act now.** Write to them.\n", ["Write to them."]),
        ("Under s. 2 of the Act it is a crime [1].", ["Under s. 2 of the Act it is a crime [1]."]),
        ("You owe £3.50 a day. Pay it back soon.", ["You owe £3.50 a day.", "Pay it back soon."]),
    ],
)
def test_statements(text, parts):
    found = [s.text for s in split_statements(text)]
    assert found == parts


def test_putting_statements_back_changes_nothing_else():
    text = "### Short answer\nIt is fraud [1]. You have six years [2].\n\n- First, write to them.\n- Then go to court."
    statements = split_statements(text)
    assert put_back(text, statements, {s.id: s.text for s in statements}) == text


# Quotes ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("dishonestly makes a false representation", True),
        ("Dishonestly  makes\na false representation,", True),
        ("A person commits an offence ... intends to make a gain", True),
        ("dishonestly makes a true representation", False),
        ("an offence", False),  # too short to prove anything
        ("", False),
    ],
)
def test_a_quote_must_really_be_in_the_law(quote, found):
    assert bool(find_quote(LAW, quote)) is found


# The review --------------------------------------------------------------------------


def test_backed_statements_pass_and_their_quotes_are_kept():
    result, llm = run("Lying for gain is fraud [1].", [[check(1)]])
    assert result.text == "Lying for gain is fraud [1]."
    assert (result.confirmed, result.doubtful, result.corrected) == (1, [], 0)
    assert result.quotes == {1: ["dishonestly makes a false representation"]}
    assert len(llm.parsed) == 1


def test_a_made_up_quote_counts_for_nothing():
    made_up = check(1, quote="any lie at all is always a crime")
    result, _ = run("Any lie is a crime [1].", [[made_up], [made_up]])
    assert result.confirmed == 0
    assert result.text == "Any lie is a crime [1] (not confirmed)."


def test_a_wrong_statement_is_corrected_and_checked_again():
    result, llm = run(
        "You have three years to claim [2].",
        [[check(1, "partly", 2, None, "It is six years.")], [check(1, source=2, quote="brought within six years")]],
        [[{"id": 1, "text": "You have six years\nto claim [2]."}]],
    )
    assert result.text == "You have six years to claim [2]."
    assert (result.confirmed, result.corrected, result.doubtful) == (1, 1, [])
    assert "What is wrong: It is six years." in llm.asked(Fixes)[0]


def test_a_statement_with_no_backing_is_taken_out():
    result, _ = run(
        "### What the law says\n- It is fraud [1].\n\n### Deadlines and risks\n- You must act in 14 days [1].",
        [[check(1), check(2, "unsupported", None, None, "No source gives a deadline.")]],
        [[{"id": 2, "text": ""}]],
    )
    assert result.text == "### What the law says\n- It is fraud [1]."
    assert not result.doubtful


def test_the_wrong_source_number_is_put_right():
    result, _ = run(
        "You have six years to claim [1].", [[check(1, source=2, quote="must be brought within six years")]]
    )
    assert result.text == "You have six years to claim [1][2]."
    assert list(result.quotes) == [2]


def test_a_statement_the_checker_skipped_is_not_waved_through():
    result, _ = run("Lying for gain is fraud [1]. You have six years [2].", [[check(1)], []])
    assert result.text.endswith("You have six years [2] (not confirmed).")


def test_advice_that_states_no_rule_is_left_alone():
    result, _ = run("Write down what happened today.", [[check(1, "no_rule", None, None)]])
    assert result.text == "Write down what happened today." and result.done and not result.doubtful


def test_when_the_checker_fails_the_answer_still_goes_out():
    llm = FakeLLM(checks=[LLMError("busy")])
    result = review(llm, "Lying for gain is fraud [1].", LEDGER, Trace())
    assert result.text == "Lying for gain is fraud [1]." and not result.done


def test_with_no_law_found_there_is_nothing_to_check():
    result, llm = run("The library has no law on this.", ledger=ledger_of())
    assert not result.done and not llm.parsed


def test_the_checker_sees_only_the_sources_that_are_cited():
    _, llm = run("You have six years to claim [2].", [[check(1, source=2, quote="brought within six years")]])
    request = llm.asked(Checks)[0]
    assert "[2] Fraud Act 2006, Section 7" in request and "[1] Fraud Act" not in request
