from conftest import ledger_of, make_passage

from src.assistant.citations import check_answer


def test_a_statement_with_an_invented_source_is_marked():
    checked = check_answer("This is fraud [1]. You must claim within 14 days [7].", ledger_of(make_passage()))
    assert checked.text == "This is fraud [1]. You must claim within 14 days (no source)."
    assert checked.cited == [1]
    assert checked.unsourced == 1


def test_an_invented_source_beside_a_real_one_is_dropped():
    for text in ("This is fraud [1][7].", "This is fraud [7] [1].", "This is fraud [1, 7]."):
        checked = check_answer(text, ledger_of(make_passage()))
        assert "[1]" in checked.text and "7" not in checked.text
        assert checked.unsourced == 0


def test_grouped_citations():
    checked = check_answer("Both apply [1, 2, 9].", ledger_of(make_passage(), make_passage("3")))
    assert checked.text == "Both apply [1][2]."
    assert checked.cited == [1, 2]


def test_a_section_we_never_supplied_is_reported():
    checked = check_answer("Under section 2 and Section 999(1) you can claim [1].", ledger_of(make_passage()))
    assert checked.unsupported == ["Section 999"]


def test_lists_of_sections_are_all_checked():
    checked = check_answer("See sections 2, 45 and 46A, and Article 6.", ledger_of(make_passage()))
    assert checked.unsupported == ["Section 45", "Section 46A", "Article 6"]


def test_sections_mentioned_inside_a_source_are_fine():
    passage = make_passage(text="This applies subject to section 32 and Schedule 1.")
    assert check_answer("Section 32 may extend this [1].", ledger_of(passage)).unsupported == []


def test_us_symbols():
    checked = check_answer("See § 207 and 29 U.S.C. § 9999.", ledger_of(make_passage("207")))
    assert checked.unsupported == ["§ 9999"]


def test_time_limits_are_not_mistaken_for_sections():
    assert check_answer("Under section 2, 30 days apply [1].", ledger_of(make_passage())).unsupported == []


def test_images_are_never_loaded():
    assert "![" not in check_answer("![x](https://example.com/a.png)", ledger_of()).text


def test_links_are_not_mistaken_for_citations():
    text = "See [1](https://example.com)."
    assert check_answer(text, ledger_of(make_passage())).text == text


def test_no_sources():
    checked = check_answer("Only general background [1].", ledger_of())
    assert checked.cited == []
    assert checked.text == "Only general background (no source)."
