"""Turn statute PDFs into sections that can be cited.

Every jurisdiction prints its laws differently, so there is one small parser per
drafting style. A parser says which lines are noise (running headers, amendment
notes, footnotes) and where each section starts. Everything else is shared.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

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


def _number_key(number: str) -> tuple:
    """Sort key so that 9 < 10 < 10A < 10B < 11, and 82.4 < 82.10."""
    return tuple((int(d), s) for d, s in re.findall(r"(\d+)([A-Za-z]*)", number))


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


Start = tuple[int, int, str, str]  # (match start, body start, number, heading)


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

    starts = find_starts(text)
    sections = []
    for i, (begin, body_start, number, heading) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        chunks = _chunk(text[body_start:end], body_start, page_at)
        if chunks:
            sections.append(Section(number, _reflow(heading).strip(" .—–-"), page_at(begin), chunks))
    return sections


def _increasing(starts: list[Start]) -> list[Start]:
    """Drop false starts by keeping the longest run of rising section numbers.

    A stray "31 ..." inside section 2 would wipe out sections 3 to 30 if we
    simply trusted it. The longest run never prefers one false start over many
    real ones.
    """
    tails: list[tuple] = []  # smallest closing number for a run of each length
    tail_items: list[int] = []
    parent: list[int] = [-1] * len(starts)
    for i, item in enumerate(starts):
        key = _number_key(item[2])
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


def _with_schedules(found: list[Start], schedules: list[Start]) -> list[Start]:
    """Join sections and schedules, ignoring schedule headings printed before the last section."""
    body = _increasing(found)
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
        return _increasing(found)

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
        return _with_schedules([item for item in found if item[0] < first], schedules)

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

_UK_NOTE_LINE = re.compile(
    r"^[FMCEIX]\d+ (?:S\.|Ss\.|Words?\b|Sch|Pts?\.|Act\b|Part\b|\d{4}|By|Power|Certain|Entr|Para|Def|Reg|Art)"
)
# Footnote markers such as "[F12", and "E+W+S" marks for where a section applies.
_UK_MARKERS = re.compile(
    r"\[ ?[FMX]\d{1,4} ?|(?<![A-Z])[FMX]\d{1,4}(?![\d.]) ?|[\[\]]"
    r"|\b(?:E|W|S|N\.I\.)(?:\+(?:E|W|S|N\.I\.))+| N\.I\.$|(?: ?\. ){4,}\.?"
)
_UK_NOTES = (
    r"^(?:Textual Amendments|Marginal Citations|Modifications etc|Commencement Information|Extent Information"
    r"|Editorial Information|Annotations|Amendments \(Textual\))"
)


def uk(path: Path, pages=None) -> list[Section]:
    raw = _read_lines(path, pages=pages)
    joined: list[Line] = []
    for page, line in raw:  # an amended title is printed as "3" then "F6 General duties of..."
        if joined and re.fullmatch(r"\[?\d+[A-Z]{0,3}", joined[-1][1]) and re.match(r"^F\d+ ?[A-Z“‘]", line):
            joined[-1] = (page, f"{joined[-1][1]} {re.sub(r'^F[0-9]+ ?', '', line)}")
        else:
            joined.append((page, line))
    lines = _drop(
        joined,
        r"^SCHEDULE \d+[A-Z]* (?:–|—|-) ",
        r"^Changes to legislation:",
        r"^(?:March|January|February|April|May|June|July|August|September|October|November|December) \d{4}\. There are",
        r"^in the content and are referenced",
        r"There are changes that may be brought into force at a future date",
        r"appear in the content and are referenced",
        r"See end of Document for details",
        r"^Document Generated:",
        r"^Status: ",
        r"^\d+$",
        r"\(c\. \d+\)$",
        r"^(?:Part|PART) [\dIVXA-Z]+ (?:–|—|-) ",
        r"^[A-Z][\w ]+ Act \d{4} c\. \d+$",
    )
    lines = _after(lines, r"^\[?(?:X\d+)?\s*An Act to")

    kept: list[Line] = []
    in_notes = False
    start = re.compile(r"^(?:\[ ?)?(?:F\d+ ?)?\d+[A-Z]{0,3}[ .](?:—|[A-Z(\[‘“])|^SCHEDULE|^\[$|^\[ ?F\d+")
    for page, line in lines:
        if re.match(_UK_NOTES, line):
            in_notes = True
        elif in_notes and (start.match(line) or re.match(r"^\(\w{1,4}\) [A-Za-z]", line)):
            in_notes = False
        if not in_notes and not _UK_NOTE_LINE.match(line):
            kept.append((page, line))

    def starts(text: str) -> list[Start]:
        schedules = _schedules(text, r"(?m)^SCHEDULE(?!S)(?: (\d+[A-Z]*))?\b.*$")
        body_end = schedules[0][0] if schedules else len(text)
        found: list[Start] = []
        for m in re.finditer(r"(?m)^(?:\[\n?)?(F)?(\d{1,5}[A-Z]{0,3})(?:\.—| ?\.| )(?=[A-Z(\[‘“])(.*)$", text):
            if m.start() >= body_end:
                break
            numbers = [m.group(2)]
            if m.group(1):  # "F710A" is footnote F7 on section 10A, so offer every split
                digits = m.group(2)
                splits = [i for i in range(1, len(digits)) if digits[i].isdigit() and digits[i] != "0"]
                numbers = [digits[i:] for i in splits]
            title = m.group(3)
            # Highest first: only one candidate per line can then join a rising run.
            for number in sorted(numbers, key=_number_key, reverse=True):
                if not title.startswith("(") and len(title) < 160:
                    found.append(_titled(text, m, number, 3))
                else:
                    found.append((m.start(), m.start(3), number, ""))
        return _increasing(found) + schedules

    sections = _build(kept, starts)
    for section in sections:
        section.heading = _UK_MARKERS.sub("", section.heading).strip(" .")
        section.chunks = [(page, _UK_MARKERS.sub("", text)) for page, text in section.chunks]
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
        return _increasing(found)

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
        return _increasing(found)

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
    r"^\d{1,2}\. (?:Subs|Ins|Omitted|Added|Rep|The |Clause|Clauses|Section|Sections|Sub-section|Certain|Now|Proviso"
    r"|Cl\.|Explanation|Chapter|Second|First|Third|Vide|See|\d).*(?:by |w\.e\.f|ibid|vide|see )"
)


def india(path: Path, pages=None) -> list[Section]:
    lines = _drop(_read_lines(path, pages=pages), r"^\d{1,3}$", _INDIA_FOOTNOTE)
    lines = _after(lines, r"^(?:An|AN) (?:Act|ACT) ", last=False)
    lines = [(page, re.sub(r"(?<![\w.])\d{1,2}\[", "[", line)) for page, line in lines]

    def starts(text: str) -> list[Start]:
        found = []
        pattern = r"(?m)^\[?(\d{1,3}[A-Z]{0,3})\. ?((?!\()[A-Z\[“][^—]{3,260}?)\.? ?(?:—|––|–|\.-)"
        for m in re.finditer(pattern, text):
            found.append((m.start(), m.end(), m.group(1), m.group(2)))
        ordinals = "FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH"
        return _with_schedules(found, _schedules(text, rf"(?m)^\[?(?:THE )?({ordinals})? ?SCHEDULE\b.*$"))

    sections = _build(lines, starts)
    for section in sections:
        section.heading = section.heading.strip("[] ")
    return sections


def india_gazette(path: Path, pages=None) -> list[Section]:
    """Gazette prints put each section's title in the outer margin."""
    lines = _read_lines(path, box=lambda w, h: (114, 40, 481, h - 82), pages=pages)
    lines = _drop(lines, r"^[_ ]+$", r"^THE GAZETTE OF INDIA")
    lines = _after(lines, r"^BE it enacted")
    ends = [i for i, (_, line) in enumerate(lines) if line.startswith("STATEMENT OF OBJECTS")]
    lines = lines[: ends[0]] if ends else lines
    titles = _margin_titles(path, pages)

    def starts(text: str) -> list[Start]:
        found = []
        for m in re.finditer(r"(?m)^(\d{1,3})\. ?(?=\(|[A-Z“])", text):
            found.append((m.start(), m.end(), m.group(1), titles.get(m.group(1), "")))
        return _with_schedules(found, _schedules(text, r"(?m)^(?:THE )?(FIRST|SECOND|THIRD)? ?SCHEDULE$"))

    return _build(lines, starts)


def _margin_titles(path: Path, pages=None) -> dict[str, str]:
    titles: dict[str, str] = {}
    expected = 1
    pdf = pdfium.PdfDocument(path)
    first, last = pages or (1, len(pdf))
    for number in range(first, min(last, len(pdf)) + 1):
        page = pdf[number - 1]
        text_page = page.get_textpage()
        body, margin = [], []
        for i in range(text_page.count_rects()):
            left, bottom, right, top = text_page.get_rect(i)
            text = text_page.get_text_bounded(left, bottom, right, top).strip()
            if not text or bottom < 40 or top > page.get_height() - 82:
                continue
            if 130 <= left <= 162 and re.match(r"^\d{1,3}\.", text):
                body.append((top, int(re.match(r"\d+", text).group())))
            elif (right < 114 or left > 479) and re.search(r"[A-Za-z]", text):
                margin.append((top, left, text))
        body.sort(reverse=True)
        margin.sort(key=lambda item: (-item[0], item[1]))
        section_tops = [(top, n) for top, n in body if expected <= n <= expected + 6]
        if section_tops:
            expected = section_tops[-1][1] + 1
        for i, (top, n) in enumerate(section_tops):
            floor = section_tops[i + 1][0] if i + 1 < len(section_tops) else 0
            words = [text for y, _, text in margin if top + 4 >= y > floor + 4]
            title = re.sub(r"\s+", " ", " ".join(words))
            title = re.split(r"(?<=[a-z])\. ", title + " ")[0]
            titles[str(n)] = title.strip(" .")[:160]
        text_page.close()
        page.close()
    pdf.close()
    return titles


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
    "india_gazette": india_gazette,
}


def extract(path: Path, parser: str, pages: tuple[int, int] | None = None) -> list[Section]:
    return PARSERS[parser](Path(path), pages=pages)
