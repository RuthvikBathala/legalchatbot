"""Guards against the old problem: files that weren't the law they claimed to be."""

import re

import pypdfium2 as pdfium
import pytest

from src.library.extract import PARSERS
from src.library.sources import DATA_DIR, countries
from src.pipeline.intake import DOMAINS
from src.pipeline.safety import HELP

ALL = [(code, source) for code, country in countries().items() for source in country.sources]
IDS = [f"{code}-{source.id}" for code, source in ALL]

# Words that must be printed near the start of each file, where the title alone isn't a fair test.
PRINTED_TITLE = {
    "18 U.S.C.": "TITLE 18",
    "Fed. R. Crim. P.": "Federal Rules of Criminal Procedure",
    "21 U.S.C.": "TITLE 21",
    "29 U.S.C.": "TITLE 29",
    "42 U.S.C.": "TITLE 42",
    "PIPEDA": "Personal Information Protection",
    "Criminal Code (Cth)": "Criminal Code Act 1995",
    "Code on Wages Bill, 2019": "THE CODE ON WAGES, 2019",
    "POCSO Act, 2012": "PROTECTION OF CHILDREN FROM SEXUAL OFFENCES ACT, 2012",
    "GDPR": "(EU) 2016/679",
    "AI Act": "2024/1689",
    "General Product Safety Regulation": "2023/988",
    "European Climate Law": "2021/1119",
    "Constitution Act, 1982": "CONSTITUTION ACTS",
    "Constitution Act, 1867": "CONSTITUTION ACTS",
}


def squash(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


@pytest.mark.parametrize(("code", "source"), ALL, ids=IDS)
def test_file_is_the_law_it_says_it_is(code, source):
    pdf = pdfium.PdfDocument(DATA_DIR / code / source.file)
    text = "".join(pdf[i].get_textpage().get_text_bounded() for i in range(min(5, len(pdf))))
    assert squash(PRINTED_TITLE.get(source.short, source.short)) in squash(text)


@pytest.mark.parametrize(("code", "source"), ALL, ids=IDS)
def test_entry_is_complete(code, source):
    assert source.parser in PARSERS
    assert source.url.startswith("https://")
    assert source.as_of
    assert set(source.topics) <= set(DOMAINS)


def test_every_pdf_is_listed():
    listed = {(code, source.file) for code, source in ALL}
    on_disk = {(path.parent.name, path.name) for path in DATA_DIR.glob("*/*.pdf")}
    on_disk = {(folder, name) for folder, name in on_disk if folder != "misfiled"}
    assert on_disk == listed


def test_every_country_has_help():
    assert set(HELP) == set(countries())
