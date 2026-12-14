"""Table extraction, context lines, rank fusion and passage collapsing (no network or DB needed)."""

from datetime import date

import pandas as pd

from edgar_rag.narrative import chunk_context, split_into_sections, table_pieces
from edgar_rag.query import collapse_repeats, fuse
from edgar_rag.tables import section_tables, table_texts

# As edgartools renders it: currency symbols and spacers in their own columns, a header over the
# "$" column, "(in millions ...)" read as a negative number, and a header cell broken over two lines.
SPANNED = """|               |     |   Three Months Ended
        September 30, |        |     |      |        |
|               |     |                 2026 |        |     | 2025 |        |
|:--------------|:----|:---------------------|-------:|:----|:-----|-------:|
|               |     | -in millions of KWhs |        |     |      |        |
| Residential   |     | $                    |  9,631 |     | $    |  8,842 |
| Commercial    |     |                      |  8,475 |     |      |  7,355 |
| Growth        |     |                      |     21 | %   |      |     14 |""".split("\n")


def test_table_is_compacted_under_its_headers():
    assert table_texts(SPANNED, "Summary of KWh Energy Sales") == ["\n".join([
        "Summary of KWh Energy Sales",
        "Three Months Ended September 30,",
        "2026 | 2025",
        "(in millions of KWhs)",
        "Residential | $9,631 | $8,842",
        "Commercial | 8,475 | 7,355",
        "Growth | 21% | 14",
    ])]


def test_long_table_is_split_with_its_header_repeated():
    rows = ["| (in millions) | 2026 | 2025 |"] + [f"| Line item number {i} of a long schedule | {i},000 | {i},500 |" for i in range(1, 90)]
    chunks = table_texts(rows, "Schedule")
    assert len(chunks) > 1
    assert all(c.startswith("Schedule\n(in millions) | 2026 | 2025\n") for c in chunks)
    assert sum(c.count("Line item") for c in chunks) == 89  # no row lost or repeated


def test_contents_and_fragments_are_not_tables():
    toc = [f"| Item {i} of the report contents | {i * 7} |" for i in range(1, 9)]
    assert table_texts(toc) == []
    assert table_texts(["| x | 1 |", "| y | 2 |"]) == []


def test_caption_skips_page_furniture():
    md = "\n".join(["The following table summarizes our contractual obligations:", "", "178", "", "(Unaudited)", "",
                    "| (in millions) | Total | 2026 |", "| Purchase commitments | 313,819 | 5,053 |",
                    "| Operating leases, including data centers | 4,224 | 57 |", ""])
    assert section_tables(md)[0].startswith("The following table summarizes our contractual obligations:\n")


def test_tables_are_taken_from_financial_statement_sections():
    md = "## Consolidated Balance Sheets\n" + "\n".join(
        ["| (in millions) | 2026 | 2025 |", "| Property and equipment, net of depreciation | 900 | 700 |",
         "| Total assets of the company and subsidiaries | 1,900 | 1,700 |"])
    assert [(name, i) for name, i, _ in table_pieces(split_into_sections(md))] == [("Consolidated Balance Sheets", 0)]


def test_chunk_context_names_company_form_and_fiscal_period():
    assert chunk_context("NVDA", "10-Q", date(2026, 12, 9), date(2026, 10, 25), 1, "Liquidity") == (
        "NVIDIA (NVDA) quarterly report (10-Q), Q3 fiscal 2027, quarter ended October 25, 2026 | Liquidity")
    assert chunk_context("MSFT", "10-K", date(2026, 7, 29), date(2026, 6, 30), 6, "HEADER") == (
        "Microsoft (MSFT) annual report (10-K), fiscal 2026, year ended June 30, 2026")
    assert chunk_context("ANT", "424B4", date(2026, 11, 19), None, 12, "Business") == (
        "Anthropic (ANT) IPO prospectus (424B4), filed November 19, 2026 | Business")


def test_fusion_rewards_agreement():
    scores = fuse([1, 2, 3], [4, 2, 5])
    assert max(scores, key=scores.get) == 2
    assert set(scores) == {1, 2, 3, 4, 5}


def _hits(*rows):
    return pd.DataFrame([{"ticker": "AMZN", "kind": kind, "filing_date": filed, "chunk_text": chunk, "relevance": rel}
                         for kind, filed, chunk, rel in rows])


def test_same_paragraph_with_other_figures_keeps_the_relevant_period():
    df = _hits(("text", date(2022, 4, 29), "AWS sales increased 37% in Q1 2022, compared to the prior year.", 0.9),
               ("text", date(2026, 4, 30), "AWS sales increased 28% in Q1 2026, compared to the prior year.", 0.6))
    kept = collapse_repeats(df)
    assert len(kept) == 1
    assert kept.iloc[0]["filing_date"] == date(2022, 4, 29)  # the latest used to replace it
    assert kept.iloc[0]["repeats"] == 1 and kept.iloc[0]["last_filed"] == date(2026, 4, 30)


def test_tables_of_different_periods_stay_apart():
    df = _hits(("table", date(2026, 4, 30), "(in millions) | 2026\nCommercial | 8,475", 0.8),
               ("table", date(2026, 7, 30), "(in millions) | 2026\nCommercial | 9,122", 0.7))
    assert len(collapse_repeats(df)) == 2
