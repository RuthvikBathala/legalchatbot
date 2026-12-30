"""LegalChatbot: describe a legal problem, get an answer that quotes the law."""

from __future__ import annotations

import logging

import streamlit as st

from src.library.sources import Country, countries
from src.pipeline.answer import stream_answer
from src.pipeline.citations import CheckedAnswer, check_answer
from src.pipeline.config import Settings, load_settings
from src.pipeline.intake import DOMAINS, Intake, run_intake
from src.pipeline.limits import DailyLimit
from src.pipeline.llm import LLM, LLMError
from src.pipeline.retriever import Library, Passage
from src.pipeline.safety import HELP, help_message, spot_urgency

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx2").setLevel(logging.WARNING)
log = logging.getLogger("legalchatbot")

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


def get_llm(settings: Settings) -> LLM:
    return LLM(settings)


# --------------------------------------------------------------------------
# One visitor's conversation
# --------------------------------------------------------------------------


def reset() -> None:
    st.session_state.update(
        messages=[],  # what is on screen: role, text, and for answers the sources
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


def show_sources(passages: list[Passage], checked: CheckedAnswer) -> None:
    if checked.unsupported:
        names = ", ".join(checked.unsupported)
        st.warning(
            f"This answer mentions {names}, which isn't in the sources below. Check it before you rely on it.",
            icon=":material/rule:",
        )
    if not checked.cited:
        st.info(
            "Nothing in this answer is quoted from the law library, so treat it as general background only.",
            icon=":material/info:",
        )
        return
    count = len(checked.cited)
    with st.expander(f"Read the law quoted here ({count} {'source' if count == 1 else 'sources'})"):
        for number in sorted(checked.cited):
            passage = passages[number - 1]
            title = f"**[{number}] {passage.label}**"
            if passage.heading:
                title += f"  \n{passage.heading}"
            st.markdown(title)
            if update := passage.source.update(passage.number):
                st.markdown(f"**Newer than the text below:** {update}")
            st.text(passage.text)
            note = f"Text as of {passage.source.as_of}."
            if passage.page:
                note += f" Page {passage.page} of our copy."
            link = passage.source.link(passage.number)
            st.markdown(f":small[{note} [Check the official version]({link})]")


def show_message(message: dict) -> None:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message.get("help"):
            st.error(message["help"], icon=":material/call:")
        st.markdown(message["text"])
        if "checked" in message:
            show_sources(message["passages"], message["checked"])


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
        if "checked" in message and message["checked"].cited:
            quoted = [
                f"[{n}] {message['passages'][n - 1].label}\n{message['passages'][n - 1].text}"
                for n in sorted(message["checked"].cited)
            ]
            parts.append("### Law quoted\n\n" + "\n\n".join(quoted))
    return "\n\n".join(parts) + "\n"


# --------------------------------------------------------------------------
# Working out a reply
# --------------------------------------------------------------------------


def notes_before(country: Country, intake: Intake) -> str:
    """What the reader must know before the answer, decided by code, not the model."""
    notes = []
    if intake.other_country and intake.other_country.lower() not in country.name.lower():
        notes.append(
            f"You mentioned {intake.other_country}, but this answer uses {country.demonym} law. "
            "Use Start over to change country."
        )
    if intake.domains and not country.covering(intake.domains):
        areas = " or ".join(DOMAINS[d].lower() for d in intake.domains)
        notes.append(f"The library has no {country.demonym} law on {areas} yet, so this can only be general.")
    return "\n\n".join(notes)


def reply(country: Country, settings: Settings) -> None:
    state = st.session_state
    user_texts = [m["text"] for m in state.messages if m["role"] == "user"]
    follow_up = state.stage == "answered"
    help_text = help_message(country.code, spot_urgency(user_texts[-1]))

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        # Help comes first and doesn't depend on the model working.
        help_slot = st.empty()
        if help_text:
            help_slot.error(help_text, icon=":material/call:")

        if state.asked >= settings.max_questions_per_session:
            raise LLMError("You've reached the limit for one conversation. Use Start over to begin a new one.")
        if not get_daily_limit(settings.max_questions_per_day).take():
            raise LLMError("The assistant has answered all it can today. Please come back tomorrow.")
        state.asked += 1

        llm = get_llm(settings)
        with st.spinner("Reading what you wrote..."):
            intake = run_intake(llm, country, conversation())
        if not help_text:
            help_text = help_message(country.code, intake.urgent)
            if help_text:
                help_slot.error(help_text, icon=":material/call:")

        if not intake.is_legal and not follow_up:
            say(
                "Tell me about a legal problem or question and I'll look up the law. "
                "For example: what happened, when, and what you want to sort out.",
                help=help_text,
            )
            state.pending = False
            return

        if state.stage == "start" and intake.follow_up_questions and not state.skip_questions:
            questions = "\n".join(f"- {question}" for question in intake.follow_up_questions)
            say(f"A few details would make the answer more useful:\n\n{questions}", help=help_text)
            state.stage, state.pending = "questions", False
            return

        with st.spinner("Looking up the law..."):
            library = get_library(country.code)
            # The questions are often vague ("Is this an offence?") and would crowd out the right Act.
            if queries := intake.search_queries or intake.legal_questions:
                passages = library.search(queries, topics=intake.domains)
            else:
                passages = library.search([user_texts[-1][:300]], topics=intake.domains, own_words=True)

        before = notes_before(country, intake)
        if before:
            st.markdown(before)
        written = st.write_stream(stream_answer(llm, country, intake, passages, conversation(), follow_up))
        checked = check_answer(str(written), passages)
        log.info("answered country=%s passages=%d cited=%d", country.code, len(passages), len(checked.cited))

    text = f"{before}\n\n{checked.text}" if before else checked.text
    say(text, help=help_text, passages=passages, checked=checked)
    state.stage, state.pending = "answered", False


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
        country, ready = show_start(settings)
        state.country = country.code
    else:
        country, ready = countries()[state.country], True
        st.markdown(f":small[**{country.demonym} law.** General information, not legal advice.]")
        for message in state.messages:
            show_message(message)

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

    show_sidebar(country, settings)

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
