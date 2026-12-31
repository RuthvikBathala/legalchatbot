"""The research loop, with a scripted model and the real library."""

from datetime import date

import pytest
from conftest import FakeLLM, calls

from src.assistant import agent
from src.assistant.agent import Answer, Assistant, Discard, Draft, Help, NotLegal, Questions, Step
from src.assistant.evidence import Ledger
from src.assistant.intake import Intake
from src.assistant.llm import BrokenOff, LLMError
from src.assistant.tracing import Usage
from src.assistant.wires import Reply, ToolOutput
from src.library.search import Library
from src.library.sources import countries

READ = ("read_section", {"law": "Fraud Act 2006", "section": "2", "part": 1})
SAY = [{"role": "user", "content": "Someone tricked me into sending money"}]


@pytest.fixture
def ask(uk_library):
    def run(llm, conversation=SAY, ledger=None, max_steps=6, **options):
        assistant = Assistant(llm, uk_library, max_steps, today=date(2026, 12, 30))
        return list(assistant.reply(conversation, Ledger() if ledger is None else ledger, **options))

    return run


def outputs(turn: dict) -> list[str]:
    return [entry.text for entry in turn["log"] if isinstance(entry, ToolOutput)]


def test_it_researches_then_answers_then_checks(ask):
    llm = FakeLLM(turns=[calls(READ), "This may be fraud [1]."])
    events = ask(llm)
    answer = events[-1]
    assert isinstance(answer, Answer) and answer.text == "This may be fraud [1]."
    assert [e.label for e in answer.exhibits] == ["Fraud Act 2006, Section 2"]
    assert answer.review.done and answer.review.confirmed == 1
    assert [e.text for e in events if isinstance(e, Step)] == [
        "Reading what you wrote",
        "Looking up the law",
        "Read Fraud Act 2006, Section 2",
        "Checking each statement against the law",
    ]
    assert "Mentioned in" in outputs(llm.streamed[1])[0]


def test_the_first_search_is_done_for_it(ask):
    llm = FakeLLM()
    ask(llm)
    briefing = llm.streamed[0]["log"][-1]["content"]
    assert "TODAY: Wednesday 30 December 2026" in briefing
    assert "They sent money." in briefing
    assert "[1] Fraud Act 2006, Section 2" in briefing
    assert "### Short answer" in briefing


def test_sections_that_could_hold_an_exception_are_listed_from_the_start(ask):
    llm = FakeLLM(intake={"search_queries": ["right not to be unfairly dismissed"], "domains": ["employment_law"]})
    ask(llm)
    briefing = llm.streamed[0]["log"][-1]["content"]
    listed = briefing.split("SECTIONS THAT MENTION THEM")[1].split("HOW TO ANSWER")[0]
    assert "- Employment Rights Act 1996, Section 108: Qualifying period of employment (mentions [" in listed


def test_short_sections_are_shown_whole_from_the_start():
    """The appeal and the days to make it in are in section 19(1). This search only matches later subsections."""
    intake = {"search_queries": ["second appeal lies with the Information Commission"], "domains": []}
    llm = FakeLLM(intake=intake)
    list(Assistant(llm, Library(countries()["india"])).reply(SAY, Ledger()))
    found = llm.streamed[0]["log"][-1]["content"].split("SECTIONS THAT MENTION THEM")[0]
    assert "may within thirty days from the expiry of such period" in " ".join(found.split())


def test_what_could_take_the_right_away_is_looked_for_in_the_same_law(ask):
    intake = {
        "search_queries": ["right not to be unfairly dismissed"],
        "limit_queries": ["do not apply to employment in police service"],
        "domains": ["employment_law"],
    }
    llm = FakeLLM(intake=intake)
    ask(llm)
    found = llm.streamed[0]["log"][-1]["content"].split("SECTIONS THAT MENTION THEM")[0]
    assert "Employment Rights Act 1996, Section 200" in found

    del intake["limit_queries"]
    llm = FakeLLM(intake=intake)
    ask(llm)
    found = llm.streamed[0]["log"][-1]["content"].split("SECTIONS THAT MENTION THEM")[0]
    assert "Employment Rights Act 1996, Section 200" not in found


def test_code_says_so_when_a_section_does_not_exist(ask):
    llm = FakeLLM(answer="### Short answer\nThere is no section 999. Lying to gain money is a crime [1].")
    asked = [
        {"role": "user", "content": "Section 999 of the Fraud Act 2006 gives me compensation, and so does section 2."}
    ]
    answer = ask(llm, asked)[-1]
    assert answer.text.startswith("The library's copy of Fraud Act 2006 has no Section 999.")
    assert "Section 2." not in answer.text.split("###")[0]
    assert "ALREADY TOLD TO THE PERSON" in llm.streamed[0]["log"][-1]["content"]
    assert answer.checked.unsupported == []  # it may name the section it says is missing


def test_the_standing_instructions_never_change(ask):
    """So that the provider can reuse them, for every visitor and every question."""
    llm = FakeLLM(turns=[calls(READ)])
    ledger = Ledger()
    ask(llm, ledger=ledger)
    ask(
        llm,
        [*SAY, {"role": "assistant", "content": "x [1]."}, {"role": "user", "content": "And?"}],
        ledger,
        follow_up=True,
    )
    assert len({turn["system"] for turn in llm.streamed}) == 1
    assert {turn["key"] for turn in llm.streamed} == {"legalchatbot-uk"}
    first, second = llm.streamed[0]["log"], llm.streamed[1]["log"]
    assert second[: len(first)] == first  # within a reply the log only grows
    assert "tricked" not in llm.streamed[0]["system"]


def test_talk_before_a_tool_call_is_not_the_answer(ask):
    thinking = calls(READ)
    thinking.text = "Let me look that up."
    events = ask(FakeLLM(turns=[thinking]))
    kinds = [type(e) for e in events if isinstance(e, (Draft, Discard))]
    assert kinds == [Draft, Discard, Draft]
    assert "Let me look" not in events[-1].text


def test_an_answer_that_breaks_off_is_written_again(ask):
    events = ask(FakeLLM(turns=[BrokenOff("x"), "You may claim, unless you are a manager [1]."]))
    assert events[-1].text == "You may claim, unless you are a manager [1]."
    assert Discard in [type(e) for e in events]
    with pytest.raises(LLMError):
        ask(FakeLLM(turns=[BrokenOff("x")] * 3))


def test_an_answer_with_its_own_date_sums_is_sent_back_once(ask):
    asked = [{"role": "user", "content": "I was dismissed. My last day was 20 November 2026."}]
    read = calls(("read_section", {"law": "Employment Rights Act 1996", "section": "111", "part": 1}))
    count = calls(("calculate_deadline", {"start_date": "2026-11-20", "amount": 6, "unit": "months"}))
    for careless in ("You can claim until 20 May 2027 [1].", "You must claim within six months [1]."):
        llm = FakeLLM(turns=[read, careless, count, "The last day to claim is 19 May 2027 [1]."])
        events = ask(llm, asked)
        assert events[-1].text == "The last day to claim is 19 May 2027 [1]."
        assert "calculate_deadline" in llm.streamed[2]["log"][-1]["content"]
        assert Discard in [type(e) for e in events]

    no_date = [{"role": "user", "content": "I was dismissed."}]
    llm = FakeLLM(turns=[read, "You must claim within six months [1]."])
    assert ask(llm, no_date)[-1].text == "You must claim within six months [1]." and len(llm.streamed) == 2


def test_an_answer_that_finds_no_deadline_is_sent_to_look_for_one(ask, uk_library):
    act = uk_library.find_source("Employment Rights Act 1996")
    look = calls(("read_section", {"law": act.short, "section": "111", "part": 1}))
    for section, sent in (("112", "Section 111: Complaints"), ("95", "")):
        ledger = Ledger()
        ledger.add(uk_library.section(act, section).passages[0])  # [1]
        llm = FakeLLM(turns=["This is the law [1]. The sources do not give a deadline.", look, "Six months [2]."])
        events = ask(llm, ledger=ledger)
        assert events[-1].text.startswith("Six months") and Discard in [type(e) for e in events]
        assert sent in llm.streamed[1]["log"][-1]["content"] and "no deadline" in llm.streamed[1]["log"][-1]["content"]


def test_talk_before_the_first_heading_is_cut(ask):
    llm = FakeLLM(answer="Now I have it all.\n\n### Short answer\nYou may have a claim [1].")
    assert ask(llm)[-1].text == "### Short answer\nYou may have a claim [1]."


def test_it_cannot_research_forever(ask):
    searches = [calls(("search_law", {"query": f"fraud offence number {i}", "law": None})) for i in range(9)]
    llm = FakeLLM(turns=searches[:2])
    assert ask(llm, max_steps=3)[-1].text == "You may have a claim [1]."
    assert [turn["use_tools"] for turn in llm.streamed] == [True, True, False]
    assert "Write the answer now" in llm.streamed[-1]["log"][-1]["content"]
    assert llm.streamed[-1]["tools"]  # still listed, so the cached prompt still matches


def test_a_model_that_ignores_the_limit_gets_one_more_chance(ask):
    llm = FakeLLM(turns=[calls(READ), calls(READ)])
    assert ask(llm, max_steps=2)[-1].text == "You may have a claim [1]."
    with pytest.raises(LLMError, match="empty answer"):
        ask(FakeLLM(turns=[calls(READ)] * 3), max_steps=2)


def test_it_stops_when_the_tokens_are_spent(ask, monkeypatch):
    monkeypatch.setattr(agent, "MAX_INPUT_TOKENS", 1000)
    turn = calls(READ)
    turn.usage = Usage(input=2000)
    llm = FakeLLM(turns=[turn])
    ask(llm)
    assert [t["use_tools"] for t in llm.streamed] == [True, False]


def test_every_call_gets_an_answer_even_when_there_are_too_many(ask):
    many = calls(*[("search_law", {"query": f"fraud {i}", "law": None}) for i in range(9)])
    llm = FakeLLM(turns=[many])
    ask(llm)
    results = outputs(llm.streamed[1])
    assert len(results) == 9
    assert sum("Too many calls" in text for text in results) == 3


def test_a_bad_call_does_not_end_the_reply(ask):
    llm = FakeLLM(turns=[calls(("read_section", {"law": "Fraud Act 2006", "section": "999", "part": 1}))])
    assert isinstance(ask(llm)[-1], Answer)
    assert "has no section" in outputs(llm.streamed[1])[0]


def test_sources_keep_their_numbers_in_a_follow_up(ask):
    ledger, llm = Ledger(), FakeLLM()
    ask(llm, ledger=ledger)
    before = [(e.n, e.label) for e in ledger]
    talk = [
        *SAY,
        {"role": "assistant", "content": "You may have a claim [1]."},
        {"role": "user", "content": "And tax?"},
    ]
    ask(llm, talk, ledger, follow_up=True)
    briefing = llm.streamed[-1]["log"][-1]["content"]
    assert "SOURCES YOU CITED EARLIER\n\n[1] Fraud Act 2006" in briefing
    assert "follow-up question" in briefing and "### Short answer" not in briefing
    assert [(e.n, e.label) for e in ledger][: len(before)] == before


def test_dates_from_the_tool_may_be_used_and_others_may_not(ask):
    count = ("calculate_deadline", {"start_date": "2026-11-20", "amount": 6, "unit": "months"})
    asked = [{"role": "user", "content": "My last day was 20 November 2026"}]
    read = ("read_section", {"law": "Employment Rights Act 1996", "section": "111", "part": 1})
    right = ask(FakeLLM(turns=[calls(read, count), "The last day to claim is 19 May 2027 [1]."]), asked)[-1]
    assert "not confirmed" not in right.text
    wrong = ask(FakeLLM(turns=["The last day to claim is 19 June 2027 [1]."] * 2), asked)[-1]
    assert "19 June 2027 [1] (not confirmed)." in wrong.text


def test_questions_come_back_only_when_allowed(ask):
    llm = FakeLLM(intake={"follow_up_questions": ["When?"]})
    assert ask(llm)[-1] == Questions(("When?",))
    assert not llm.streamed
    assert isinstance(ask(llm, may_ask=False)[-1], Answer)


def test_small_talk_ends_early_but_not_in_a_follow_up(ask):
    llm = FakeLLM(intake={"is_legal": False})
    assert ask(llm)[-1] == NotLegal()
    assert isinstance(ask(llm, follow_up=True)[-1], Answer)


def test_help_comes_before_the_model_is_asked(ask, uk_library):
    llm = FakeLLM(error=LLMError("busy"))
    replies = Assistant(llm, uk_library).reply([{"role": "user", "content": "My husband beats me"}], Ledger())
    assert "999" in next(replies).text
    with pytest.raises(LLMError):
        list(replies)


def test_the_model_can_spot_danger_that_the_word_list_misses(ask):
    events = ask(FakeLLM(intake={"urgent": "danger"}))
    assert [type(e) for e in events].index(Help) == 1


def test_notes_are_added_by_code(ask):
    truncated = Reply("You may have a claim [1].", truncated=True)
    text = ask(FakeLLM(intake={"other_country": "France"}, turns=[truncated]))[-1].text
    assert text.startswith("You mentioned France, but this answer uses UK law.")
    assert "cut short" in text


def test_when_the_library_has_nothing_the_model_is_told(ask):
    llm = FakeLLM(intake={"search_queries": ["zzqx vfgh"], "domains": []}, answer="The library has no law on this.")
    answer = ask(llm)[-1]
    assert "None. If your own searches find nothing" in llm.streamed[0]["log"][-1]["content"]
    assert not answer.exhibits


def test_nothing_typed_reaches_the_log(ask, caplog):
    caplog.set_level("DEBUG")
    ask(FakeLLM(turns=[calls(("search_law", {"query": "secret words", "law": None}))]))
    assert "secret words" not in caplog.text and "tricked" not in caplog.text
    assert "tool_calls=" in caplog.text


def test_intake_is_a_model_of_its_own(ask):
    llm = FakeLLM()
    ask(llm)
    assert [shape for shape, *_ in llm.parsed][0] is Intake
