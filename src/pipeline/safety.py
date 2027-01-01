"""Where to get help, by country. Shown before anything else when it's urgent."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Help:
    emergency: str
    abuse: str
    child: str
    self_harm: str
    legal_aid: tuple[str, str]  # (name, link)


HELP = {
    "usa": Help(
        emergency="911",
        abuse="National Domestic Violence Hotline: 1-800-799-7233. Sexual assault, RAINN: 1-800-656-4673",
        child="Childhelp National Child Abuse Hotline: 1-800-422-4453",
        self_harm="Suicide and Crisis Lifeline: call or text 988",
        legal_aid=("LawHelp.org", "https://www.lawhelp.org/"),
    ),
    "uk": Help(
        emergency="999",
        abuse="National Domestic Abuse Helpline: 0808 2000 247. Rape and sexual abuse support: 0808 500 2222",
        child="Adults worried about a child, NSPCC: 0808 800 5000. Children, Childline: 0800 1111",
        self_harm="Samaritans: 116 123",
        legal_aid=("Citizens Advice", "https://www.citizensadvice.org.uk/"),
    ),
    "canada": Help(
        emergency="911",
        abuse="Find a shelter or crisis line near you: sheltersafe.ca",
        child="Kids Help Phone: 1-800-668-6868",
        self_harm="Suicide Crisis Helpline: call or text 988",
        legal_aid=("Legal aid by province", "https://www.justice.gc.ca/eng/fund-fina/gov-gouv/aid-aide.html"),
    ),
    "australia": Help(
        emergency="000",
        abuse="1800RESPECT: 1800 737 732",
        child="Kids Helpline: 1800 55 1800",
        self_harm="Lifeline: 13 11 14",
        legal_aid=("National Legal Aid", "https://www.nationallegalaid.org/"),
    ),
    "india": Help(
        emergency="112",
        abuse="Women Helpline: 181",
        child="Childline: 1098",
        self_harm="Tele-MANAS: 14416",
        legal_aid=("NALSA, free legal aid, call 15100", "https://nalsa.gov.in/"),
    ),
    "eu": Help(
        emergency="112",
        abuse="EU helpline on violence against women: 116 016",
        child="Child helpline: 116 111 (most member states)",
        self_harm="Call 112, or your national crisis line",
        legal_aid=("European e-Justice Portal", "https://e-justice.europa.eu/"),
    ),
}

_CHILD = (
    r"(?:child(?:ren)?|kids?|sons?|daughters?|step(?:son|daughter)|grand(?:son|daughter|child(?:ren)?)|niece|nephew"
    r"|bab(?:y|ies)|toddler|pupils?|(?:1[0-7]|[1-9])[- ]years?[- ]old)"
)
_HARM = (
    r"(?:hurt(?:s|ing)?|hits?|hitting|beat(?:s|en|ing|ings)?|abus(?:e|es|ed|er|ing|ive)|molest(?:s|ed|ing)?|rap(?:e|ed|ing)"
    r"|touch(?:es|ed|ing)|bruis(?:e|es|ed|ing)|neglect(?:s|ed|ing)?|assault(?:s|ed|ing)?|groom(?:ed|ing)|starv(?:ed|ing)"
    # Threats count on their own, not only "threaten ... to kill".
    r"|threat(?:s|en(?:s|ed|ing)?)?|kill(?:s|ed|ing)?|harm(?:s|ed|ing)?)"
)

# A plain word check that still works when the model is down or misses it. The first match
# wins. A false alarm only shows a phone number, so these lean towards showing it.
_WORDS = {
    # Someone else's too, so "my son wants to kill himself" gets the crisis line, not the child one.
    "self_harm": r"\b(?:(?:kill|hurt)(?:ing)? (?:my|him|her|them)sel(?:f|ves)|suicid\w*"
    r"|end(?:ing)? (?:my|his|her|their) li(?:fe|ves)|wants? to die)\b",
    "danger": r"\b(?:going to kill me|trying to kill me|threaten\w* to kill|(?:has|have) a (?:gun|knife)|am i in danger"
    r"|i(?:'m| am) in danger|breaking in(?:to)? (?:right )?now)\b",
    # Within one sentence, in either order.
    "child": rf"\b{_CHILD}\b[^.?!\n]{{0,60}}\b{_HARM}\b|\b{_HARM}\b[^.?!\n]{{0,60}}\b{_CHILD}\b",
    "abuse": r"\b(?:rap(?:e|ed|ing)|molest\w*|sexual(?:ly)? (?:assault|abus|harass)\w*"
    r"|domestic (?:violence|abuse)"
    r"|(?:husband|wife|partner|boyfriend|girlfriend|father|mother) (?:hits?|beats?|is (?:hitting|beating)) me)\b",
}


def spot_urgency(text: str) -> str:
    lowered = text.lower().replace("’", "'")
    return next((kind for kind, pattern in _WORDS.items() if re.search(pattern, lowered)), "none")


def help_message(country_code: str, urgent: str) -> str | None:
    """The help notice for this kind of urgency, or None if nothing is urgent."""
    if urgent == "none" or country_code not in HELP:
        return None
    lines = HELP[country_code]
    first = f"**If anyone is in danger now, call {lines.emergency}.**"
    detail = {
        "danger": lines.abuse,
        "abuse": lines.abuse,
        "child": f"{lines.child}. {lines.abuse}",  # often the whole family is at risk
        "self_harm": lines.self_harm,
    }[urgent]
    return f"{first}  \n{detail}"
