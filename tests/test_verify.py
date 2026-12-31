from datetime import date

import pytest
from conftest import FakeLLM, ledger_of, make_passage

from src.assistant.evidence import Deadline
from src.assistant.llm import LLMError
from src.assistant.tracing import Trace
from src.assistant.verify import (
    MAY_BE_A_DEADLINE,
    Background,
    Checks,
    Fixes,
    dates,
    find_quote,
    never_say_no_deadline,
    put_back,
    review,
    split_statements,
)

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


def test_a_removed_statement_leaves_no_gap():
    text = "### Steps\n1. Write to them now.\n2. Pay them ten pounds.\n3. Go to court.\n\n"
    text += "It is fraud too. You have six years. Act now please."
    statements = split_statements(text)
    texts = {s.id: "" if "pounds" in s.text or "six" in s.text else s.text for s in statements}
    assert put_back(text, statements, texts) == (
        "### Steps\n1. Write to them now.\n3. Go to court.\n\nIt is fraud too. Act now please."
    )


def test_however_goes_when_the_sentence_before_it_does():
    text = "### Short answer\nYou get 5,000 euros. However, you may claim for damage."
    text += "\n\n- It is so. However, it depends on facts."
    statements = split_statements(text)
    texts = {s.id: "" if "5,000" in s.text else s.text for s in statements}
    expected = "### Short answer\nYou may claim for damage.\n\n- It is so. However, it depends on facts."
    assert put_back(text, statements, texts) == expected


def test_an_answer_never_says_that_there_is_no_deadline():
    for claim in (
        "The sources provided in the library do not specify a strict deadline for filing a complaint.",
        "The sources do not provide any deadlines or specific procedural risks for your situation.",
        "The law does not set a time limit for this (not confirmed).",
        "The provided sources do not specify a final deadline for filing a complaint for unpaid wages [1].",
        "There is no specific deadline provided in the sources for filing a complaint with the Commissioner.",
    ):
        text = never_say_no_deadline(f"### Deadlines and risks\n{claim} Ask a lawyer to be sure.")
        assert text == f"### Deadlines and risks\n{MAY_BE_A_DEADLINE} Ask a lawyer to be sure."
    for fine in (
        "The Act does not set a time limit for this [3].",
        "You must claim within six months [2].",
        "You are not eligible, so no deadline for such a complaint applies to you [8].",
    ):
        assert never_say_no_deadline(fine) == fine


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


# Dates ------------------------------------------------------------------------------


def test_reading_dates():
    assert dates("by 19 May 2027, or 1st of June, or March 3, 2026") == [(5, 19, 2027), (6, 1, None), (3, 3, 2026)]
    assert dates("You may 2 or 3 times ask. In May 2027 it ends. Within 30 days.") == []


BACKGROUND = Background("Wednesday 30 December 2026", "My last day was 20/11/2026. I worked there for five years.")


@pytest.mark.parametrize(
    ("answer", "fine"),
    [
        ("Your last day was 20 November 2026.", True),
        ("Your last day was November 20.", True),
        ("You had to claim by 20 May 2027, which has passed.", False),
        ("Your last day was 20 November 2025.", False),
    ],
)
def test_a_date_must_come_from_somewhere(answer, fine):
    llm = FakeLLM(checks=[{"checks": [check(1, "no_rule", None, None)]}])
    result = review(llm, answer, LEDGER, Trace(), BACKGROUND)
    assert (result.doubtful == []) is fine
    assert "TODAY: Wednesday 30 December 2026" in llm.asked(Checks)[0]


@pytest.mark.parametrize(
    ("statement", "fine"),
    [
        ("You worked there for 5 years and left on 20 November 2026.", True),
        ("Write to your employer and keep a copy.", True),
        ("Deadlines often exist, so ask a lawyer soon.", True),
        ("The main time limit is six months.", False),
        ("The main deadline is 20 May 2027.", True),
        ("Six months from 20 November 2026 ends on 20 May 2027.", True),
        ("The main deadline is 19 May 2027.", False),
        ("You have three months, until 20 May 2027.", False),
        ("Section 207B says you must try to settle first.", False),
        ("You are entitled to your job back.", False),
        ("Give them 14 days to reply.", False),
    ],
)
def test_law_without_a_source_is_caught_even_if_the_checker_waves_it_through(statement, fine):
    worked_out = Deadline("The last day is 20 May 2027.", date(2027, 5, 20), 6, "months", "Some Act, Section 1")
    background = Background(BACKGROUND.today, BACKGROUND.said, (worked_out,))
    for verdict in (check(1, "no_rule", None, None), check(1, "supported", None, "the last day is 20 May 2027")):
        result = review(FakeLLM(checks=[{"checks": [verdict]}]), statement, LEDGER, Trace(), background)
        assert (result.doubtful == []) is fine


def test_an_answer_may_say_that_a_section_is_missing_if_code_found_that():
    note = "The library's copy of Fraud Act 2006 has no Section 999. Check that number with whoever gave it to you."
    for text, fine in (
        ("The Fraud Act 2006 does not contain a section 999.", True),
        ("The Fraud Act 2006 does not contain a section 998.", False),
    ):
        llm = FakeLLM(checks=[{"checks": [check(1, "no_rule", None, None)]}])
        result = review(llm, text, LEDGER, Trace(), Background("", "", missing=(note,)))
        assert (result.doubtful == []) is fine
        assert note in llm.asked(Checks)[0]


def test_a_deadline_that_no_section_sets_is_not_trusted():
    guess = Deadline("The last day is 20 May 2027.", date(2027, 5, 20), 6, "months", law="")
    llm = FakeLLM(checks=[{"checks": [check(1, "no_rule", None, None)]}])
    result = review(llm, "The main deadline is 20 May 2027.", LEDGER, Trace(), Background("", "", (guess,)))
    assert "(not confirmed)" in result.text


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


def test_a_correction_that_pastes_the_law_is_refused():
    pasted = [{"id": 1, "text": f"[1] {LAW} {LAW} {LAW}"}]
    result, _ = run("Any lie is a crime [1].", [[check(1, "unsupported", None, None, "Too wide.")]], [pasted])
    assert result.text == "Any lie is a crime [1] (not confirmed)." and result.corrected == 0
    pasted = [{"id": 1, "text": f"{LAW[:-1]} [1]."}]  # short, but still word for word
    result, _ = run("Any lie at all is always a crime [1].", [[check(1, "unsupported")]], [pasted])
    assert "(not confirmed)" in result.text


@pytest.mark.parametrize("only_a_number", ["[1]", "[1].", " [1] ."])
def test_a_correction_that_is_only_a_number_keeps_the_statement_and_checks_it_again(only_a_number):
    """A small model really did this, and its numbers took the place of whole sentences."""
    fix = [{"id": 1, "text": only_a_number}]
    answer = "Lying on purpose is a crime. Write it all down."
    first = [check(1, "unsupported"), check(2, "no_rule")]
    result, _ = run(answer, [first, [check(1)]], [fix])
    assert result.text == "Lying on purpose is a crime [1]. Write it all down." and result.doubtful == []
    result, _ = run(answer, [first, [check(1, "unsupported")]], [fix])
    assert result.text == "Lying on purpose is a crime [1] (not confirmed). Write it all down."


@pytest.mark.parametrize("nothing", ["", " ", ".", "**"])
def test_a_correction_without_words_removes_the_statement(nothing):
    checks = [[check(1, "unsupported"), check(2, "no_rule")]]
    result, _ = run("Any lie is a crime [1]. Write it all down.", checks, [[{"id": 1, "text": nothing}]])
    assert result.text == "Write it all down."


def test_a_label_is_not_a_statement_but_a_rule_with_a_colon_is():
    label = "- **Housing Act 1988, Section 21(1)**: Your landlord must go to court.\n"
    rule = "- The time limit is two years: Start before then."
    assert [s.text for s in split_statements(label + rule)] == [
        "Your landlord must go to court.",
        "The time limit is two years:",
        "Start before then.",
    ]


def test_a_source_number_at_the_start_moves_to_the_end():
    fix = [{"id": 1, "text": "[2] You have six years to claim."}]
    first, second = [check(1, "partly", 2, None, "Six.")], [check(1, source=2, quote="brought within six years")]
    result, _ = run("You have three years to claim [2].", [first, second], [fix])
    assert result.text == "You have six years to claim [2]."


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


def test_a_source_number_is_never_taken_on_trust():
    unsure = [check(1, "no_rule", None, None)]
    result, _ = run("Go to court within ten days [1].", [unsure], [[{"id": 1, "text": "Go to court soon."}]])
    assert result.text == "Go to court soon."
    result, _ = run("Go to court within ten days [1].", [unsure])
    assert result.text == "Go to court within ten days [1] (not confirmed)."


def test_when_the_correction_fails_the_problem_is_still_marked():
    llm = FakeLLM(checks=[{"checks": [check(1, "unsupported")]}], fixes=[LLMError("busy")])
    result = review(llm, "Any lie is a crime [1].", LEDGER, Trace())
    assert result.text == "Any lie is a crime [1] (not confirmed)." and result.done
    fixed = {"fixes": [{"id": 1, "text": "Lying for gain is a crime [1]."}]}
    llm = FakeLLM(checks=[{"checks": [check(1, "unsupported")]}, LLMError("busy")], fixes=[fixed])
    result = review(llm, "Any lie is a crime [1].", LEDGER, Trace())
    assert result.text == "Any lie is a crime [1] (not confirmed)."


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
