"""Data-quality checks over the stored facts and chunks (no network).

    python -m edgar_rag check

Each check returns a DataFrame of offending rows; an empty frame is a pass.
"""

import pandas as pd
from sqlalchemy import text

from . import config, db

# Four discrete quarters must sum to the fiscal year. Where a company recast a year after the
# fact, the latest full-year figure and the quarters can legitimately be on different bases
# (the quarters are never all re-reported). And some companies' own figures do not add up: the
# reported Q1-Q3 differ from the reported nine months (rounding, or catch-up entries booked
# year-to-date only), and the derived Q4 = year - nine months inherits that gap. A mismatch is
# only a defect when neither applies.
_QUARTER_SUMS = """
WITH clean AS MATERIALIZED (
    SELECT ticker, concept, COALESCE(segment, '') AS segment, fiscal_year, fiscal_quarter, fiscal_period,
           label, value, is_derived
    FROM financial_facts_clean
    WHERE fiscal_period IN ('Q', '9M', 'FY') AND unit = 'USD_millions'
      AND statement_type IN ('income_statement', 'cashflow', 'segment', 'product_revenue')
), q AS (
    SELECT ticker, concept, segment, fiscal_year, max(label) AS label, sum(value) AS quarters,
           count(*) AS n, count(*) FILTER (WHERE is_derived) AS n_derived
    FROM clean WHERE fiscal_period = 'Q'
    GROUP BY ticker, concept, segment, fiscal_year
), fy AS (
    SELECT ticker, concept, segment, fiscal_year, value AS full_year
    FROM clean WHERE fiscal_period = 'FY'
), ytd AS (
    -- the company's own Q1-Q3 against its own nine-month figure
    SELECT n.ticker, n.concept, n.segment, n.fiscal_year, q3.quarters - n.value AS gap
    FROM clean n
    JOIN (SELECT ticker, concept, segment, fiscal_year, sum(value) AS quarters
          FROM clean WHERE fiscal_period = 'Q' AND fiscal_quarter <= 3 AND NOT is_derived
          GROUP BY 1, 2, 3, 4 HAVING count(*) = 3) q3
      ON q3.ticker = n.ticker AND q3.concept = n.concept AND q3.fiscal_year = n.fiscal_year
     AND q3.segment = n.segment
    WHERE n.fiscal_period = '9M'
), restated AS (
    -- line item x fiscal year where some period was reported with more than one value
    SELECT DISTINCT ticker, concept, segment, fiscal_year FROM (
        SELECT f.ticker, COALESCE(s.series_concept, f.concept) AS concept, COALESCE(f.segment, '') AS segment, f.fiscal_year
        FROM financial_facts f
        LEFT JOIN fact_series s
          ON s.ticker = f.ticker AND s.statement_type = f.statement_type AND s.concept = f.concept
         AND s.label = f.label
        WHERE NOT f.is_derived AND f.period_type = 'duration'
        GROUP BY 1, 2, 3, 4, f.period_start, f.period_end
        HAVING count(DISTINCT f.value) > 1
    ) x
)
SELECT q.ticker, q.fiscal_year, q.concept, NULLIF(q.segment, '') AS segment, q.label, q.quarters, fy.full_year,
       q.quarters - fy.full_year AS difference, q.n_derived,
       (r.ticker IS NOT NULL) AS restated,
       COALESCE(q.n_derived = 1 AND abs(y.gap - (q.quarters - fy.full_year)) < 0.5, FALSE) AS as_reported
FROM q
JOIN fy ON fy.ticker = q.ticker AND fy.concept = q.concept AND fy.fiscal_year = q.fiscal_year
       AND fy.segment = q.segment
LEFT JOIN restated r ON r.ticker = q.ticker AND r.concept = q.concept AND r.fiscal_year = q.fiscal_year
       AND r.segment = q.segment
LEFT JOIN ytd y ON y.ticker = q.ticker AND y.concept = q.concept AND y.fiscal_year = q.fiscal_year
       AND y.segment = q.segment
WHERE q.n = 4 AND abs(q.quarters - fy.full_year) > greatest(1, abs(fy.full_year) * 0.005)
ORDER BY q.ticker, q.fiscal_year, q.concept
"""


def quarter_sums():
    """Line items whose four quarters do not sum to the fiscal year (0.5% / $1M tolerance)."""
    with db.get_engine().connect() as conn:
        # The planner has no statistics for the materialized CTEs, guesses one row and picks
        # nested loops, which take minutes here; hash joins take seconds.
        conn.execute(text("SET LOCAL enable_nestloop = off"))
        return pd.read_sql(text(_QUARTER_SUMS), conn)


# A filing whose narrative is a fraction of what the same company's other filings of that form
# yield was almost certainly mis-parsed (the status columns only catch zero chunks).
THIN_SHARE = 0.4
# Filings that are short as filed, so not a parsing problem.
KNOWN_THIN = {
    "0000004904-20-000007",  # AEP 10-K for 2019: MD&A and financial statements are in Exhibit 13 (annual report)
}

_THIN_FILINGS = """
WITH typical AS (
    SELECT ticker, filing_type, percentile_cont(0.5) WITHIN GROUP (ORDER BY n_chunks) AS median, count(*) AS n
    FROM filings WHERE n_chunks IS NOT NULL GROUP BY ticker, filing_type
)
SELECT f.ticker, f.filing_type, f.filing_date, f.accession, f.n_chunks, t.median AS typical_chunks
FROM filings f JOIN typical t USING (ticker, filing_type)
WHERE t.n >= 4 AND f.n_chunks < :share * t.median AND NOT f.accession = ANY(:known)
ORDER BY f.ticker, f.filing_date
"""


def thin_filings():
    """Filings with far fewer narrative chunks than is typical for that company and form."""
    with db.get_engine().connect() as conn:
        return pd.read_sql(text(_THIN_FILINGS), conn, params={"share": THIN_SHARE, "known": list(KNOWN_THIN)})


def capped_sections():
    """Sections cut off at the per-section chunk cap (text after the cap was dropped)."""
    from .narrative import MAX_CHUNKS_PER_SECTION, TOC_MAX_CHUNKS_PER_SECTION
    with db.get_engine().connect() as conn:
        return pd.read_sql(text("""
            SELECT ticker, filing_type, filing_date, accession, section, count(*) AS chunks
            FROM document_chunks WHERE kind = 'text' GROUP BY 1, 2, 3, 4, 5
            HAVING count(*) IN (:cap, :toc_cap) ORDER BY 1, 3
        """), conn, params={"cap": MAX_CHUNKS_PER_SECTION, "toc_cap": TOC_MAX_CHUNKS_PER_SECTION})


def unembedded_chunks():
    """Chunks with no embedding, or one by a model other than the configured (queries would not match it)."""
    with db.get_engine().connect() as conn:
        return conn.execute(text("SELECT count(*) FROM document_chunks WHERE embedding IS NULL "
                                 "OR embedding_model IS DISTINCT FROM :m"), {"m": config.EMBEDDING_MODEL}).scalar()


def run():
    """Print every check's result. Returns the number of unexplained problems."""
    sums = quarter_sums()
    cause = sums["restated"].map({True: "restated", False: "unexplained"})
    cause = cause.mask(~sums["restated"] & sums["as_reported"], "as reported")
    counts = cause.value_counts()
    print(f"Quarter sums: {len(sums)} line-item years where four quarters differ from the fiscal year; "
          f"{counts.get('restated', 0)} follow a restatement, {counts.get('as reported', 0)} are in the filings "
          f"themselves (reported Q1-Q3 do not sum to the reported nine months), "
          f"{counts.get('unexplained', 0)} unexplained")
    if not sums.empty:
        print(sums.groupby(["ticker", cause.rename("cause")]).size().unstack(fill_value=0).to_string())
    columns = ["ticker", "fiscal_year", "label", "segment", "quarters", "full_year", "difference"]
    for title in ("as reported", "unexplained"):
        rows = sums.loc[cause == title, columns]
        if not rows.empty:
            print(f"\n{title.capitalize()}:")
            print(rows.to_string(index=False, na_rep="", max_colwidth=60))
    unexplained = sums[cause == "unexplained"]
    problems = len(unexplained)
    for title, frame in (("Thin filings (narrative far below the company's norm)", thin_filings()),
                         ("Sections cut off at the chunk cap", capped_sections())):
        print(f"\n{title}: {len(frame)}")
        if not frame.empty:
            print(frame.to_string(index=False))
        problems += len(frame)
    missing = unembedded_chunks()
    print(f"\nChunks without a {config.EMBEDDING_MODEL} embedding: {missing:,}")
    return problems + (1 if missing else 0)
