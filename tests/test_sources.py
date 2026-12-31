"""Guards against the old problem: files that weren't the law they claimed to be."""

import gzip
import re

import pypdfium2 as pdfium
import pytest

from src.assistant.intake import DOMAINS
from src.assistant.safety import HELP
from src.library.extract import PARSERS, extract
from src.library.sources import DATA_DIR, countries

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
    "Sexual Harassment of Women at Workplace Act, 2013": "Sexual Harassment of Women at Workplace (Prevention",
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
    path = DATA_DIR / code / source.file
    if path.suffix == ".gz":
        text = re.search(r"<dc:title>(.*?)</dc:title>", gzip.decompress(path.read_bytes()).decode())[1]
    else:
        pdf = pdfium.PdfDocument(path)
        text = "".join(pdf[i].get_textpage().get_text_bounded() for i in range(min(5, len(pdf))))
    assert squash(PRINTED_TITLE.get(source.short, source.short)) in squash(text)


@pytest.mark.parametrize(("code", "source"), ALL, ids=IDS)
def test_entry_is_complete(code, source):
    assert source.parser in PARSERS
    assert source.url.startswith("https://")
    assert source.as_of
    assert set(source.topics) <= set(DOMAINS)


def test_every_file_is_listed():
    listed = {(code, source.file) for code, source in ALL}
    on_disk = {(path.parent.name, path.name) for path in DATA_DIR.glob("*/*.*")}
    on_disk = {(folder, name) for folder, name in on_disk if folder != "unused"}
    assert on_disk == listed


def test_updates_name_real_sections():
    for code, source in ALL:
        if source.updates:
            numbers = {s.number for s in extract(DATA_DIR / code / source.file, source.parser, source.pages)}
            assert all(sections <= numbers for sections, _ in source.updates)


def test_uk_links_go_to_the_section():
    source = countries()["uk"].source("housing_act_1988")
    assert source.link("21") == "https://www.legislation.gov.uk/ukpga/1988/50/section/21"
    assert source.link("Schedule 2") == "https://www.legislation.gov.uk/ukpga/1988/50/schedule/2"
    assert source.link("Schedule") == "https://www.legislation.gov.uk/ukpga/1988/50/schedule"


def test_every_country_has_help():
    assert set(HELP) == set(countries())
