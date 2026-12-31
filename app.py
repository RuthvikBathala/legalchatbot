"""LegalChatbot: describe a legal problem, get an answer that quotes the law."""

from __future__ import annotations

import html
import logging

import streamlit as st

from src.assistant.agent import Answer, Assistant, Discard, Draft, Help, NotLegal, Questions, Step
from src.assistant.citations import NO_SOURCE
from src.assistant.config import Settings, load_settings
from src.assistant.evidence import Exhibit, Ledger
from src.assistant.limits import DailyLimit
from src.assistant.llm import LLM, LLMError
from src.assistant.safety import HELP, help_message, spot_urgency
from src.assistant.verify import NOT_CONFIRMED
from src.library.search import Library
from src.library.sources import Country, countries

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx2").setLevel(logging.WARNING)
log = logging.getLogger("legalchatbot")

LONG_SECTION = 1200  # characters. Longer law gets a box of its own to scroll in
MARK = '<mark style="background: rgba(76, 160, 120, 0.3); color: inherit">'

AVATARS = {"user": ":material/person:", "assistant": ":material/balance:"}

EXAMPLES = {
    "usa": [
        "I worked 55 hours a week for months and was never paid overtime.",
        "Someone opened credit cards in my name.",
        "I was fired after I reported unsafe conditions at work.",
    ],
    "uk": [
        "Someone tricked me into sending them £2,000 online.",
        "My landlord wants me out by the end of the month.",
        "The shop won't refund my broken laptop.",
    ],
    "canada": [
        "My bank fired me after ten years without giving a reason.",
        "An ex shared my private photos online.",
        "I was arrested and nobody told me why.",
    ],
    "australia": [
        "I was offered money to help a company win a contract abroad.",
        "I gave wrong details on a government form. What could happen?",
        "I took part in something without knowing it was illegal.",
    ],
    "india": [
        "The builder has delayed my flat by three years.",
        "Someone cheated me of 2 lakh in a fake investment.",
        "The cheque someone gave me bounced.",
    ],
    "eu": [
        "I want a company to delete everything it holds about me.",
        "My job application was rejected by an automated system.",
        "A product I bought was recalled. What am I owed?",
    ],
}


# --------------------------------------------------------------------------
# Things shared by every visitor
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Opening the law library...")
def get_library(code: str) -> Library:
    return Library(countries()[code])


@st.cache_resource
def get_daily_limit(limit: int) -> DailyLimit:
    return DailyLimit(limit)


@st.cache_resource
def get_llm(settings: Settings) -> LLM:
    return LLM(settings)


# --------------------------------------------------------------------------
# One visitor's conversation
# --------------------------------------------------------------------------


def reset() -> None:
    st.session_state.update(
        messages=[],  # what is on screen: role, text, and for answers the sources and checks
        ledger=Ledger(),  # the law found so far, so a source keeps its number
        stage="start",  # start -> questions -> answered
        pending=False,  # the last message still needs a reply
        skip_questions=False,
        asked=0,
        error=None,
    )


def submit(text: str) -> None:
    st.session_state.messages.append({"role": "user", "text": text.strip()})
    st.session_state.pending = True
    st.session_state.error = None


def answer_now() -> None:
    st.session_state.skip_questions = True
    st.session_state.pending = True
    st.session_state.error = None


def say(text: str, **extra) -> None:
    st.session_state.messages.append({"role": "assistant", "text": text, **extra})


def conversation() -> list[dict[str, str]]:
    return [{"role": m["role"], "content": m["text"]} for m in st.session_state.messages if m["text"]]


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def show_warnings(answer: Answer) -> None:
    checked, review = answer.checked, answer.review
    if checked.unsupported:
        names = ", ".join(checked.unsupported)
        st.warning(
            f"This answer mentions {names}, which isn't in the sources below. Check it before you rely on it.",
            icon=":material/rule:",
        )
    if checked.unsourced:
        st.warning(
            f"Anything marked \"{NO_SOURCE}\" pointed to a source that doesn't exist. Don't rely on it.",
            icon=":material/link_off:",
        )
    if review.doubtful:
        st.warning(
            f'Anything marked "{NOT_CONFIRMED}" could not be matched to the words of the law. Don\'t rely on it.',
            icon=":material/rule:",
        )
    if not checked.cited:
        st.info(
            "Nothing in this answer is quoted from the law library, so treat it as general background only.",
            icon=":material/info:",
        )
    elif not review.done:
        st.warning(
            "The second check of this answer couldn't run this time. Compare it with the law quoted below.",
            icon=":material/rule:",
        )
    elif review.confirmed:
        count = review.confirmed
        what = "1 statement was" if count == 1 else f"{count} statements were"
        st.markdown(f":small[:material/check: {what} matched to the exact words of the law, highlighted below.]")


def highlight(text: str, quotes: list[str]) -> str:
    """The law as HTML, with the words the answer rests on marked."""
    text = html.escape(text)
    for quote in sorted({html.escape(q) for q in quotes}, key=len, reverse=True):
        text = text.replace(quote, f"{MARK}{quote}</mark>", 1)
    return f'<div style="white-space: pre-wrap; font-size: 0.9rem; line-height: 1.5">{text}</div>'


def show_source(exhibit: Exhibit, quotes: list[str]) -> None:
    title = f"**[{exhibit.n}] {exhibit.label}**"
    if exhibit.heading:
        title += f"  \n{exhibit.heading}"
    st.markdown(title)
    if exhibit.update:
        st.html(highlight(f"Newer than the text below: {exhibit.update}", quotes))
    text = exhibit.text
    long = len(text) > LONG_SECTION
    if buried := [quote for quote in quotes if text.find(quote) > LONG_SECTION / 2]:
        st.html("<br>".join(highlight(quote, [quote]) for quote in buried))
    with st.container(height=280 if long else "content", border=long):
        st.html(highlight(text, quotes))
    note = f"Text as of {exhibit.source.as_of}."
    if exhibit.page:
        note += f" Page {exhibit.page} of our copy."
    st.markdown(f":small[{note} [Check the official version]({exhibit.source.link(exhibit.number)})]")


def show_sources(answer: Answer) -> None:
    show_warnings(answer)
    if not answer.exhibits:
        return
    count = len(answer.exhibits)
    with st.expander(f"Read the law quoted here ({count} {'source' if count == 1 else 'sources'})"):
        for exhibit in answer.exhibits:
            show_source(exhibit, answer.review.quotes.get(exhibit.n, []))


def show_message(message: dict) -> None:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message.get("help"):
            st.error(message["help"], icon=":material/call:")
        st.markdown(message["text"])
        if "answer" in message:
            show_sources(message["answer"])
            with st.expander("How this was researched"):
                st.markdown("\n".join(f"- {step}" for step in message["steps"]))


def show_sidebar(country: Country, settings: Settings) -> None:
    with st.sidebar:
        st.header("LegalChatbot")
        name, link = HELP[country.code].legal_aid
        st.subheader("Talk to a person")
        st.markdown(f"[{name}]({link})")
        st.subheader("Your privacy")
        contact = f" Questions: {settings.contact_email}." if settings.contact_email else ""
        st.markdown(
            f":small[What you type is sent to {settings.provider} to write the reply. This site doesn't save it, "
            f"and it's gone when you close the page.{contact}]"
        )
        st.subheader("In the library")
        if st.session_state.messages:
            st.markdown(f":small[{country.scope}]")
        with st.expander(f"{country.name}: {len(country.sources)} sources", expanded=len(country.sources) <= 5):
            for source in country.sources:
                st.markdown(f"[{source.title}]({source.url})  \n:small[As of {source.as_of}]")
        if country.code == "uk":  # the licence asks for this line
            st.markdown(
                ":small[Contains public sector information licensed under the "
                "[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).]"
            )


def show_start(settings: Settings) -> tuple[Country, bool]:
    st.title("Find out what the law says")
    st.markdown("Describe what happened. You get a plain answer with the law quoted, so you can check it yourself.")
    if not settings.api_key:  # say so before anyone types out what happened to them
        st.warning("This site isn't ready yet: its API key is missing.", icon=":material/error:")
    codes = list(countries())
    code = st.selectbox(
        "Which country's law applies?",
        codes,
        format_func=lambda c: countries()[c].name,
        key="country_choice",
    )
    country = countries()[code]
    st.markdown(f":small[{country.scope}]")
    agreed = st.checkbox(
        "I understand this is general information, not legal advice, and that it can be wrong.", key="agreed"
    )
    ready = agreed and bool(settings.api_key)
    st.markdown("**For example**")
    for i, example in enumerate(EXAMPLES[code]):
        st.button(
            example, key=f"example_{code}_{i}", on_click=submit, args=(example,), disabled=not ready, width="stretch"
        )
    st.markdown(":small[Leave out names, addresses and ID numbers. They aren't needed.]")
    return country, ready


def transcript(country: Country) -> str:
    """A plain copy to keep or take to a lawyer."""
    parts = [
        "# LegalChatbot conversation",
        f"Country: {country.name}\n\nGeneral information, not legal advice. Check it with a lawyer.",
    ]
    for message in st.session_state.messages:
        parts.append(f"## {'You' if message['role'] == 'user' else 'LegalChatbot'}\n\n{message['text']}")
        if "answer" in message and message["answer"].exhibits:
            quoted = [
                f"[{e.n}] {e.label}\n" + (f"Newer than this text: {e.update}\n" if e.update else "") + e.text
                for e in message["answer"].exhibits
            ]
            parts.append("### Law quoted\n\n" + "\n\n".join(quoted))
    return "\n\n".join(parts) + "\n"


# --------------------------------------------------------------------------
# Working out a reply
# --------------------------------------------------------------------------


def reply(country: Country, settings: Settings) -> None:
    """Run the assistant and draw what it does as it happens."""
    state = st.session_state
    if state.asked >= settings.max_questions_per_session:
        raise LLMError("You've reached the limit for one conversation. Use Start over to begin a new one.")
    if not get_daily_limit(settings.max_questions_per_day).take():
        raise LLMError("The assistant has answered all it can today. Please come back tomorrow.")
    state.asked += 1

    assistant = Assistant(get_llm(settings), get_library(country.code), settings.max_research_steps)
    events = assistant.reply(
        conversation(),
        state.ledger,
        follow_up=state.stage == "answered",
        may_ask=state.stage == "start" and not state.skip_questions,
    )
    help_text, draft, steps = None, "", []
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        help_slot = st.empty()
        progress = st.status("Working on it")
        notice, draft_slot = st.empty(), st.empty()
        for event in events:
            match event:
                case Help(text):
                    help_text = text
                    help_slot.error(text, icon=":material/call:")
                case Step(text):
                    steps.append(text)
                    progress.update(label=text)
                    progress.markdown(f"- {text}")
                case Draft(text):
                    if not draft:
                        notice.markdown(":small[Draft. Each statement is checked against the law before it is final.]")
                    draft += text
                    draft_slot.markdown(draft.replace("![", "["))  # never load an image a model names
                case Discard():
                    draft = ""
                    notice.empty()
                    draft_slot.empty()
                case NotLegal():
                    say(
                        "Tell me about a legal problem or question and I'll look up the law. "
                        "For example: what happened, when, and what you want to sort out.",
                        help=help_text,
                    )
                case Questions(questions):
                    listed = "\n".join(f"- {question}" for question in questions)
                    say(f"A few details would make the answer more useful:\n\n{listed}", help=help_text)
                    state.stage = "questions"
                case Answer(text):
                    say(text, help=help_text, answer=event, steps=steps)
                    state.stage = "answered"
    state.pending = False


# --------------------------------------------------------------------------
# The page
# --------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="LegalChatbot", page_icon=":material/balance:", layout="centered")
    settings = load_settings()
    if "messages" not in st.session_state:
        reset()
    state = st.session_state

    if not state.messages:
        with st.container():  # one block, so it goes at once when the conversation starts
            country, ready = show_start(settings)
        state.country = country.code
    else:
        country, ready = countries()[state.country], True
        st.markdown(f":small[**{country.demonym} law.** General information, not legal advice.]")
        for message in state.messages:
            show_message(message)
    show_sidebar(country, settings)

    if state.pending:
        try:
            reply(country, settings)
        except LLMError as error:
            state.error, state.pending = str(error), False
        except FileNotFoundError:
            log.exception("library missing")
            state.error, state.pending = "The law library for this country isn't available right now.", False
        except Exception:  # never show a visitor a stack trace
            log.exception("reply failed")
            state.error, state.pending = "Something went wrong. Please try again.", False
        st.rerun()

    if state.error:
        last = next((m["text"] for m in reversed(state.messages) if m["role"] == "user"), "")
        urgent_help = help_message(country.code, spot_urgency(last))
        if urgent_help:  # still shown when the model is down
            st.error(urgent_help, icon=":material/call:")
        st.warning(state.error, icon=":material/error:")
        if state.messages and state.messages[-1]["role"] == "user":
            st.button("Try again", on_click=lambda: state.update(pending=True, error=None))

    if state.stage == "questions" and not state.error:
        st.button("Skip and answer now", on_click=answer_now)
    if state.messages:
        with st.container(horizontal=True):
            if state.stage == "answered":
                st.download_button(
                    "Save this conversation",
                    transcript(country),
                    file_name="legalchatbot-conversation.md",
                    mime="text/markdown",
                    icon=":material/download:",
                )
            st.button("Start over", icon=":material/restart_alt:", on_click=reset)

    prompts = {
        "start": "What happened?",
        "questions": "Answer in your own words",
        "answered": "Ask a follow-up question",
    }
    if ready:
        placeholder = prompts[state.stage]
    else:
        placeholder = "Tick the box above to begin" if settings.api_key else "Not available yet"
    text = st.chat_input(placeholder, max_chars=settings.max_input_chars, disabled=not ready)
    if text and text.strip():
        submit(text)
        st.rerun()


main()
