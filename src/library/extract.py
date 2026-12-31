"""Turn statutes into sections that can be cited.

The UK publishes its law as data. Everywhere else we start from the official PDF.

Every jurisdiction prints its laws differently, so there is one small parser per
drafting style. A parser says which lines are noise (running headers, amendment
notes, footnotes) and where each section starts. Everything else is shared.
"""

from __future__ import annotations

import bisect
import gzip
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import pypdfium2 as pdfium

MAX_CHUNK_CHARS = 1500
MIN_CHUNK_CHARS = 40

Line = tuple[int, str]  # (page number starting at 1, text)


@dataclass
class Section:
    number: str
    heading: str
    page: int
    chunks: list[tuple[int, str]] = field(default_factory=list)  # (page, text)
    place: str = ""  # "Part III, Division XIV: Unjust Dismissal", which "this Division" refers to


# --------------------------------------------------------------------------
# Reading PDFs
# --------------------------------------------------------------------------


def _read_lines(path: Path, box: Callable | None = None, pages: tuple[int, int] | None = None) -> list[Line]:
    """Return the text lines of a PDF. `box(width, height)` limits the area read."""
    lines: list[Line] = []
    pdf = pdfium.PdfDocument(path)
    try:
        first, last = pages or (1, len(pdf))
        for number in range(first, min(last, len(pdf)) + 1):
            page = pdf[number - 1]
            text_page = page.get_textpage()
            if box:
                left, bottom, right, top = box(*page.get_size())
                text = text_page.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
            else:
                text = text_page.get_text_bounded()
            text = re.sub(r"[\x02\ufffe\u00ad](?:\r?\n)?", "", text)  # hyphen at the end of a wrapped line
            for raw in text.replace("\r", "\n").split("\n"):
                line = re.sub(r"[\u00a0\u2002\u2003\t ]+", " ", raw).strip()
                if line:
                    lines.append((number, line))
            text_page.close()
            page.close()
    finally:
        pdf.close()
    return lines


def _drop(lines: Iterable[Line], *patterns: str) -> list[Line]:
    noise = re.compile("|".join(f"(?:{p})" for p in patterns))
    return [(page, line) for page, line in lines if not noise.search(line)]


def _after(lines: list[Line], pattern: str, last: bool = False) -> list[Line]:
    """Keep the lines from the first (or last) match of `pattern` onwards."""
    hits = [i for i, (_, line) in enumerate(lines) if re.search(pattern, line)]
    if not hits:
        raise ValueError(f"start marker not found: {pattern}")
    return lines[hits[-1] if last else hits[0] :]


# --------------------------------------------------------------------------
# Splitting into sections and chunks
# --------------------------------------------------------------------------


Start = tuple[int, int, str, str]  # (match start, body start, number, heading)


def _number_key(number: str) -> tuple:
    """Sort key so that 9 < 10 < 10A < 10B < 11, and 82.4 < 82.10."""
    return tuple((int(d), s) for d, s in re.findall(r"(\d+)([A-Za-z]*)", number))


def _decimal_key(number: str) -> tuple:
    """Canada squeezes new sections in like decimals: 251 < 251.001 < 251.01 < 251.1 < 251.101 < 251.11 < 252."""
    whole, *rest = number.split(".")
    return (int(whole), *rest)


def _us_key(number: str) -> tuple:
    """300z < 300aa: Congress starts again with two letters when it runs out."""
    return tuple((n, len(letters), letters) for n, letters in _number_key(number))


def _australian_order(starts: list[Start]) -> Callable[[str], tuple]:
    """Australia prints 80.1A before 80.1, but 104.28A after 104.28. So letters at the end don't count,
    and the printed order decides."""
    order: dict[str, tuple] = {}
    for position, (_, _, number, _) in enumerate(starts):
        *front, (last, _) = _number_key(number)
        order.setdefault(number, (*front, (last,), position))
    return order.__getitem__


def _reflow(text: str) -> str:
    """Join wrapped lines but keep a new line before (a), (1), (i) and similar."""
    marker = r"\(?[0-9a-zA-Z]{1,5}(?:\.\d+)?\)\s|\d{1,2}\. [A-Z]|Provided|Explanation|Illustration|Note"
    text = re.sub(rf"\n(?!{marker})", " ", text)
    return re.sub(r" {2,}", " ", text).strip()


def _chunk(body: str, start: int, page_at: Callable[[int], int]) -> list[tuple[int, str]]:
    """Pack a section's paragraphs into chunks, never mixing two sections."""
    pieces: list[tuple[int, str]] = []
    offset = start
    for paragraph in re.split(r"(?=\n(?:\(?[0-9a-zA-Z]{1,5}(?:\.\d+)?\)\s|\d{1,2}\. [A-Z]))", body):
        while len(paragraph) > MAX_CHUNK_CHARS:
            cut = max(paragraph.rfind(mark, 200, MAX_CHUNK_CHARS) for mark in (". ", "; ", ".\n", ";\n", "\n"))
            cut = cut + 1 if cut > 0 else MAX_CHUNK_CHARS
            pieces.append((offset, paragraph[:cut]))
            offset += cut
            paragraph = paragraph[cut:]
        pieces.append((offset, paragraph))
        offset += len(paragraph)

    chunks: list[tuple[int, str]] = []
    current, current_start = "", start
    for piece_start, piece in pieces:
        if current and len(current) + len(piece) > MAX_CHUNK_CHARS:
            chunks.append((page_at(current_start), _reflow(current)))
            current = ""
        if not current.strip():
            current_start = piece_start
        current += piece
    if current.strip():
        chunks.append((page_at(current_start), _reflow(current)))
    return [(page, text) for page, text in chunks if len(re.sub(r"[^A-Za-z]", "", text)) >= MIN_CHUNK_CHARS]


_LEVELS = {"PART": 0, "CHAPTER": 1, "DIVISION": 1, "SECTION": 2}


def _places(text: str) -> tuple[list[int], list[str]]:
    """Where each Part, Chapter and Division starts, and how to name what follows it."""
    offsets, names, current = [], [], {}
    for m in re.finditer(
        r"(?m)^(PART|CHAPTER|DIVISION|SECTION|Section(?=.*\n[A-Z])) ((?:[IVXL]+|\d+)[A-Z]?(?:\.\d+)?)$", text
    ):
        level = _LEVELS[m[1].upper()]
        if level == 2 and 1 not in current:  # not a heading, but a line that happens to end "... Section 5"
            continue
        current = {k: v for k, v in current.items() if k < level} | {level: f"{m[1].title()} {m[2]}"}
        offsets.append(m.start())
        names.append(_place_name(list(current.values()), _place_title(text[m.end() + 1 : m.end() + 400].split("\n"))))
    return offsets, names


def _place_title(lines: list[str]) -> str:
    title = ""
    for line in lines[:3]:
        title = f"{title} {line}".strip()
        if not re.search(r"(?:,|\b(?:and|or|of|for|the|to|in|by|with))$", title):
            break
    letters = sum(len(word) == 1 for word in title.split())
    if not re.match(r"[A-Z][A-Za-z’',\- ]{3,}", title) or letters > 3:  # "O F S A L E S"
        return ""
    return title


def _place_name(levels: list[str], title: str) -> str:
    title = title.capitalize() if title.isupper() else title
    return ", ".join(levels) + (f": {title}" if title and levels else "")


def _build(lines: list[Line], find_starts: Callable[[str], list[Start]]) -> list[Section]:
    offsets, pages, parts, position = [], [], [], 0
    for page, line in lines:
        offsets.append(position)
        pages.append(page)
        parts.append(line)
        position += len(line) + 1
    text = "\n".join(parts)

    def page_at(offset: int) -> int:
        return pages[max(0, bisect.bisect_right(offsets, offset) - 1)]

    starts, (place_offsets, places) = find_starts(text), _places(text)
    sections = []
    for i, (begin, body_start, number, heading) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        chunks = _chunk(text[body_start:end], body_start, page_at)
        if chunks:
            at = bisect.bisect_right(place_offsets, begin) - 1
            place = places[at] if at >= 0 and re.match(r"\d", number) else ""  # a schedule is in no Part
            sections.append(Section(number, _reflow(heading).strip(" .—–-"), page_at(begin), chunks, place))
    return sections


def _increasing(starts: list[Start], key_of: Callable[[str], tuple] = _number_key) -> list[Start]:
    """Drop false starts by keeping the longest run of rising section numbers.

    A stray "31 ..." inside section 2 would wipe out sections 3 to 30 if we
    simply trusted it. The longest run never prefers one false start over many
    real ones.
    """
    tails: list[tuple] = []  # smallest closing number for a run of each length
    tail_items: list[int] = []
    parent: list[int] = [-1] * len(starts)
    for i, item in enumerate(starts):
        key = key_of(item[2])
        if not key:
            continue
        at = bisect.bisect_left(tails, key)
        parent[i] = tail_items[at - 1] if at else -1
        if at == len(tails):
            tails.append(key)
            tail_items.append(i)
        elif tails[at] != key:  # the first print of a repeated number wins
            tails[at] = key
            tail_items[at] = i
    kept, i = [], tail_items[-1] if tail_items else -1
    while i >= 0:
        kept.append(starts[i])
        i = parent[i]
    return kept[::-1]


def _schedules(text: str, pattern: str) -> list[Start]:
    """Give each schedule its own entry so it is not cited as the last section."""
    found: list[Start] = []
    seen: set[str] = set()
    for m in re.finditer(pattern, text):
        name = next((group for group in m.groups() if group), "")
        label = f"{name.title()} Schedule" if len(name) > 4 else f"Schedule {name}".strip()
        if label not in seen:
            seen.add(label)
            found.append((m.start(), m.end(), label, ""))
    return found


def _with_schedules(
    found: list[Start], schedules: list[Start], key_of: Callable[[str], tuple] = _number_key
) -> list[Start]:
    """Join sections and schedules, ignoring schedule headings printed before the last section."""
    body = _increasing(found, key_of)
    last = body[-1][0] if body else 0
    return body + [item for item in schedules if item[0] > last]


def _wrapped_title(text: str, end: int, first_line: str) -> int:
    """Return where a heading really ends when it runs onto a second line."""
    line_end = text.find("\n", end + 1)
    if line_end < 0:
        return end
    following = text[end + 1 : line_end]
    after = text[line_end + 1 : line_end + 2]
    lower = following[:1].islower()
    long_title = len(first_line) > 55 and len(following) < 60 and after == "("
    if following and not following.endswith((".", ";", ":", "—", ",")) and (lower or long_title):
        return line_end
    return end


def _titled(text: str, m: re.Match, number: str, group: int) -> Start:
    end = _wrapped_title(text, m.end(), m.group(group))
    return (m.start(), end, number, text[m.start(group) : end])


# --------------------------------------------------------------------------
# United States Code
# --------------------------------------------------------------------------

_US_NOTES = re.compile(
    r"^(?:\((?:Added |As added|As amended|Pub\. L\.|R\.S\. ?§|[A-Z][a-z]+\.? \d{1,2}, \d{4}, (?:ch|Pub|title|No)\.?)"
    r"|(?:EDITORIAL|STATUTORY|HISTORICAL AND REVISION|NOTES OF ADVISORY|REFERENCES IN TEXT"
    r"|AMENDMENTS$|CODIFICATION$))"
)


def uscode(path: Path, pages=None, start: str = r"^§\d+[\w–\-]*\. .+$") -> list[Section]:
    """Keep the enacted text only. Amendment history is most of the page count."""
    body: list[Line] = []
    inside = False
    for page, line in _drop(_read_lines(path, pages=pages), r"^\[Release Point", r"^\d+$"):
        if re.match(start, line):
            inside = not re.search(r"\b(?:Repealed|Omitted|Transferred|Renumbered|Abrogated)\b", line)
        elif _US_NOTES.match(line) or re.match(r"^(?:SUB)?(?:CHAPTER|PART|TITLE)\b", line) or line.startswith("[§"):
            inside = False
        if inside:
            body.append((page, line))

    def starts(text: str) -> list[Start]:
        found = []
        for m in re.finditer(r"(?m)^(?:§|Rule )(\d+[\w–\-]*(?:\.\d+)?)\. (.+)$", text):
            found.append(_titled(text, m, m.group(1), 2))
        return _increasing(found, _us_key)

    return _build(body, starts)


def us_rules(path: Path, pages=None) -> list[Section]:
    """Federal court rules, without the advisory committee's notes."""
    return uscode(path, pages, start=r"^Rule \d+(?:\.\d+)?\. [A-Z].*$")


# --------------------------------------------------------------------------
# Canada
# --------------------------------------------------------------------------


def _title_above(text: str, start: int, sentence_end: str) -> tuple[int, str]:
    """Canadian Acts print the title above the number, sometimes on two lines."""
    title_at, title = start, ""
    for _ in range(2):
        line_start = text.rfind("\n", 0, max(title_at - 1, 0)) + 1
        line = text[line_start : title_at - 1] if title_at else ""
        if not line or len(line) > 90 or re.search(sentence_end, line) or re.match(r"^\(|^[a-z]{1,4}\)", line):
            break
        title_at, title = line_start, f"{line} {title}".strip()
        if line[:1].isupper():
            return title_at, title
    return start, ""


def canada(path: Path, pages=None) -> list[Section]:
    """Federal Acts print English on the left and French on the right."""
    lines = _read_lines(path, box=lambda w, h: (0, 45, w / 2, h - 88), pages=pages)
    lines = _drop(lines, r"^Current to ", r"^Last amended on ", r"^À jour au", r"^\d+$")
    lines = _after(lines, r"^1 (?:\(1\) )?(?:This Act|This Part)")

    kept: list[Line] = []
    skipping = 0
    for page, line in lines:  # drop "R.S., 1985, c. L-2, s. 94; 1998, c. 26, s. 42." history notes
        if re.match(r"^(?:R\.S\.(?:C\.)?,|\d{4}, c\. \d|\[Repealed)", line):
            skipping = 5
        if skipping:
            skipping = 0 if line.endswith((".", "]")) else skipping - 1
            continue
        if re.match(r"^RELATED PROVISIONS|^AMENDMENTS NOT IN FORCE", line):
            break
        kept.append((page, line))

    def starts(text: str) -> list[Start]:
        found = []
        for m in re.finditer(r"(?m)^(\d{1,4}(?:\.\d+)*) (?=\(\d|[A-Z“\"])", text):
            note_at, note = _title_above(text, m.start(), r"[.;:,]$")
            found.append((note_at, m.end(), m.group(1), note))
        schedules = _schedules(text, r"(?m)^SCHEDULE(?: ([IVXL]+|\d+(?:\.\d+)?))?$")
        first = schedules[0][0] if schedules else len(text)
        return _with_schedules([item for item in found if item[0] < first], schedules, _decimal_key)

    return _build(kept, starts)


def canada_constitution(path: Path, pages=None) -> list[Section]:
    lines = _drop(_read_lines(path, pages=pages), r"^Constitution Act, \d{4}$", r"^\d+$")

    def starts(text: str) -> list[Start]:
        found = []
        for m in re.finditer(r"(?m)^(\d{1,3}[A-Z]?)\. (?=\(\d|[A-Z])", text):
            note_at, note = _title_above(text, m.start(), r"[.;:,)]$")
            found.append((note_at, m.end(), m.group(1), note))
        return _increasing(found)

    return _build(lines, starts)


# --------------------------------------------------------------------------
# United Kingdom
# --------------------------------------------------------------------------

_UK_SKIP = {"CommentaryRef", "Commentaries", "Versions", "Reference", "Footnote", "FootnoteRef", "MarginNote"}
_UK_BLOCKS = {"Text", "ListItem", "tr", "Number", "Title", "BlockAmendment", "Formula", "Part", "Chapter", "Pblock"}
_UK_ONLY = {"S": "Scotland only", "N.I.": "Northern Ireland only"}
# "Pt. 1 Ch. 2 omitted (1.5.2026 for specified purposes) by virtue of Renters' Rights Act 2025 (c. 26)":
# the words are still printed, but no longer apply to everyone. Not for "Words in s. 8" or "S. 8(6)".
_UK_PARTLY_REPEALED = re.compile(
    r"^(?:Act|(?:(?:Pt|Ch|Ss?|Sch)\. ?[\w\-]+ ?)+)(?: \([^)]*\))? ?(?:omitted|repealed|ceases? to have effect) "
    r"\((\d+\.\d+\.\d{4}) for (?:specified|certain) purposes\) by (?:virtue of )?(?:the )?(.+? \d{4})\b"
)


class _Place(NamedTuple):
    """What a UK section inherits from the parts of the Act around it."""

    heading: str = ""
    part: str = ""
    status: str = ""
    extent: str = ""
    repeal: str = ""
    levels: tuple[str, ...] = ()  # ("Part X", "Chapter I")
    title: str = ""  # of the last of them


def uk(path: Path, pages=None) -> list[Section]:
    """legislation.gov.uk publishes Acts as data, so nothing has to be guessed from a page layout.

    Each P1 is a section. A P1 inside quoted text (BlockAmendment) belongs to another Act.
    """
    root = ElementTree.fromstring(gzip.decompress(path.read_bytes()))  # noqa: S314 (files we ship)

    def tag(element) -> str:
        return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else "Commentaries"

    def plain(element) -> str:
        """All the words inside, with a new line before each numbered part."""
        name = tag(element)
        if name in _UK_SKIP:
            return ""
        words = (element.text or "") + "".join(plain(child) + (child.tail or "") for child in element)
        words = re.sub(r"[ \t\r\u00a0]+", " ", words)
        if name == "Pnumber":
            number = words.strip()
            return f"\n({number}) " if number else ""
        if name in ("td", "th"):
            return words.strip() + " | "
        return f"\n{words.strip()}\n" if name in _UK_BLOCKS else words

    notes = {
        e.get("id"): re.sub(r"\s+", " ", "".join(e.itertext())).strip() for e in root.iter() if tag(e) == "Commentary"
    }

    def repeal_note(element) -> str:
        refs = [e.get("Ref") or e.get("CommentaryRef") for e in element.iter()]
        for text in (notes.get(ref, "") for ref in dict.fromkeys(refs) if ref):
            if match := _UK_PARTLY_REPEALED.match(text):
                return f"repealed for certain cases since {match[1]} by the {match[2]}"
        return ""

    sections: list[Section] = []

    def add(element, number: str, place: _Place) -> None:
        remarks = [
            place.repeal,
            "not yet in force" if place.status == "Prospective" else "",
            _UK_ONLY.get(place.extent),
        ]
        remarks = "; ".join(remark for remark in remarks if remark)
        heading = f"{place.heading} ({remarks})".strip() if remarks else place.heading
        text = "\n".join(line.strip() for line in plain(element).split("\n") if line.strip())
        text = re.sub(r"(?m)^(\([0-9A-Za-z]{1,5}\))\n(?!\()", r"\1 ", text)
        text = re.sub(r"(?m)^(?:\(\w{1,5}\) )?(?:\. ?){3,}$\n?", "", text)  # repealed, printed as dots
        if chunks := _chunk(text, 0, lambda _: 0):
            sections.append(Section(number, heading, 0, chunks, _place_name(list(place.levels), place.title)))

    def take(element, *names: str) -> str:
        """Remove the element's own number or title from the body and return its words."""
        found = [e for e in element if tag(e) in names]
        for e in found:
            element.remove(e)
        return re.sub(r"\s+", " ", " ".join(plain(e) for e in found)).strip(" .")

    def walk(element, place: _Place) -> None:
        name = tag(element)
        status = element.get("Status") or place.status
        if name in _UK_SKIP or name == "BlockAmendment" or status in ("Repealed", "Dead"):
            return
        place = place._replace(status=status, extent=element.get("RestrictExtent") or place.extent)
        if name == "Schedule":
            number = take(element, "Number").title()
            add(
                element,
                number or "Schedule",
                _Place(take(element, "TitleBlock", "Title"), "", place.status, place.extent),
            )
        elif name == "P1":
            number = re.sub(r"[\s().]", "", take(element, "Pnumber"))
            if number:
                add(element, number, place)
        else:
            if name == "P1group":
                repeal, heading = repeal_note(element), take(element, "Title")
                if len(heading) < 25 and place.part and place.part != heading:
                    heading = f"{place.part}: {heading}".strip(": ")  # "General" says little on its own
                place = place._replace(heading=heading, repeal=repeal)
            elif name in ("Part", "Chapter", "Pblock"):
                title = take(element, "Title")
                place = place._replace(part=title if len(title) >= 12 else place.part or title)
                if level := re.match(r"(?i)(part|chapter) ([\w.]+)$", take(element, "Number")):
                    levels = place.levels[:1] if level[1].lower() == "chapter" else ()
                    place = place._replace(levels=(*levels, f"{level[1].title()} {level[2]}"), title=title)
            for child in list(element):
                walk(child, place)

    for name in ("Body", "Schedules"):
        top = next((e for e in root.iter() if tag(e) == name), None)
        if top is not None:
            walk(top, _Place())
    return sections


# --------------------------------------------------------------------------
# Australia
# --------------------------------------------------------------------------


def australia(path: Path, pages=None) -> list[Section]:
    lines = _drop(
        _read_lines(path, pages=pages),
        r"^Compilation No\.",
        r"^Authorised Version",
        r"^(?:Schedule The Criminal Code|The Criminal Code Schedule)$",
        r"^(?:Chapter|Part|Division|Subdivision|Section) \d+[\w.]*(?: |$)",
        r"(?:Chapter|Part|Division|Section) \d+[\w.]*$",
        r"^\d+ Criminal Code Act 1995$",
        r"^Criminal Code Act 1995 \d+$",
        r"\.{6,}",
    )
    lines = _after(lines, r"^An Act relating to")

    def starts(text: str) -> list[Start]:
        found = []
        for m in re.finditer(r"(?m)^(\d{1,3}[A-Z]{0,2}\.\d{1,3}[A-Z]{0,2}) ([A-Z].*)$", text):
            found.append(_titled(text, m, m.group(1), 2))
        return _increasing(found, _australian_order(found))

    return _build(lines, starts)


def australia_plain(path: Path, pages=None) -> list[Section]:
    """Commonwealth Acts that number their sections 1, 2, 2A rather than 1.1."""
    lines = _drop(
        _read_lines(path, pages=pages),
        r"^Compilation No\.",
        r"^Authorised Version",
        r"^(?:Schedule|Chapter|Part|Division|Subdivision|Section) \d+[\w\-.]*(?: |$)",
        r"(?:Schedule|Chapter|Part|Division|Section) \d+[\w\-.]*$",
        r"^\d+ [A-Z][\w ()]+ Act \d{4}$",
        r"^[A-Z][\w ()]+ Act \d{4} \d+$",
        r"\.{6,}",
    )
    lines = _after(lines, r"^An Act (?:to|relating to|about|for)")

    def starts(text: str) -> list[Start]:
        found = []
        for m in re.finditer(r"(?m)^(\d{1,3}[A-Z]{0,3}) ([A-Z].*)$", text):
            found.append(_titled(text, m, m.group(1), 2))
        return _increasing(found, _australian_order(found))

    return _build(lines, starts)


# --------------------------------------------------------------------------
# European Union
# --------------------------------------------------------------------------


def eu(path: Path, pages=None) -> list[Section]:
    lines = _drop(
        _read_lines(path, pages=pages),
        r"Official Journal of the European Union",
        r"^(?:EN )?OJ L,",
        r"^\d+/\d+\b",
        r"ELI: http",
        r"^\( ?\d+ ?\) (?:OJ|Regulation|Directive|Council|Commission|Decision|Position|See)\b",
        r"^(?:EN|L \d+/\d+)$",
    )
    lines = _after(lines, r"HA(?:VE|S) ADOPTED THIS")

    def starts(text: str) -> list[Start]:
        annexes = [
            (m.start(), m.end(), m.group(1).replace("ANNEX", "Annex"), "")
            for m in re.finditer(r"(?m)^(ANNEX(?: [IVXL]+)?)$", text)
        ]
        body_end = annexes[0][0] if annexes else len(text)
        articles = [
            _titled(text, m, m.group(1), 2)
            for m in re.finditer(r"(?m)^Article (\d+[a-z]?)\n(.+)$", text)
            if m.start() < body_end
        ]
        return _increasing(articles) + annexes

    return _build(lines, starts)


# --------------------------------------------------------------------------
# India
# --------------------------------------------------------------------------

_INDIA_FOOTNOTE = (
    r"^\d{1,2}\. (?!.*[—―])(?:Subs|Ins|Omitted|Added|Rep|The |Clause|Clauses|Section|Sections|Sub-section|Certain|Now"
    r"|Proviso|Cl\.|Explanation|Chapter|Second|First|Third|Vide|See|\d).*(?:\bby |w\.e\.f|ibid|\bvide\b|\bsee )"
)


def india(path: Path, pages=None) -> list[Section]:
    lines = _drop(_read_lines(path, pages=pages), r"^\d{1,3}$", r"^IndiaCode$", _INDIA_FOOTNOTE)
    lines = _after(lines, r"^(?i:an act) |^Preamble\W+WHEREAS")
    lines = [(page, re.sub(r"(?<![\w.])\d{1,2}\[", "[", line)) for page, line in lines]

    def starts(text: str) -> list[Start]:
        # A lookahead, so that a stray "3. Subs. by Act 23" can't swallow the section after it.
        heading = r"(?!\()[A-Za-z\[“][^—―]{3,260}?"
        number = (
            r"\[?(?:\d(?=\d{3}\.))?(\d{1,3}[A-Z]{0,3})(?: ?\.—?|(?<=\[\d\d)(?= [A-Z]))\s?"  # "1151." is note 1, s. 151
        )
        dash = r"\.? ?(?:—|―|––|–|\.-|(?<=\. )(?=\(1\)))"
        pattern = rf"(?m)^(?=({number}({heading}){dash}))"
        found = [(m.start(), m.end(1), m.group(2), m.group(3)) for m in re.finditer(pattern, text)]
        ordinals = "FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH"
        schedule = rf"(?m)^\[?(?:THE )?({ordinals})? ?SCHEDULE\b"
        # Numbered entries in a schedule are not sections, so stop at its heading.
        body_end = re.search(rf"{schedule}\.?\]?$", text)
        if body_end:
            found = [item for item in found if item[0] < body_end.start()]
        return _with_schedules(found, _schedules(text, rf"{schedule}.*$"))

    sections = _build(lines, starts)
    for section in sections:
        section.heading = section.heading.strip("[] ")
    return sections


PARSERS: dict[str, Callable] = {
    "uscode": uscode,
    "us_rules": us_rules,
    "canada": canada,
    "canada_constitution": canada_constitution,
    "uk": uk,
    "australia": australia,
    "australia_plain": australia_plain,
    "eu": eu,
    "india": india,
}


def extract(path: Path, parser: str, pages: tuple[int, int] | None = None) -> list[Section]:
    return PARSERS[parser](Path(path), pages=pages)
