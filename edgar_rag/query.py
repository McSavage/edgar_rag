"""Natural-language query interface: route with Claude, retrieve facts (SQL), text and tables (hybrid search), synthesize.

Moved out of edgar_rag_interface.ipynb so the notebook is a thin client:

    from edgar_rag.query import ask
    ask("How much did Amazon spend on capex each quarter of 2025?")
"""

import json
import math
import os
import re
from datetime import date, timedelta
from functools import lru_cache

import anthropic
import pandas as pd
from sqlalchemy import text

from . import config, db
from .metrics import METRIC_NAMES, METRICS
from .embeddings import chunk_input, embed_query, rerank, to_pgvector


# ── Claude ───────────────────────────────────────────────────

class ClaudeRefusal(RuntimeError):
    pass


@lru_cache(maxsize=1)
def claude_client():
    return anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def call_claude(prompt, max_tokens, effort=None, output_format=None):
    """One Messages API call, with server-side refusal fallback enabled."""
    output_config = {}
    if effort:
        output_config["effort"] = effort
    if output_format:
        output_config["format"] = output_format
    response = claude_client().beta.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        betas=["server-side-fallback-2026-07-01"],
        extra_body={"fallbacks": "default"},  # anthropic 0.78 predates the typed `fallbacks` param
        **({"output_config": output_config} if output_config else {}),
    )
    if response.stop_reason == "refusal":
        details = getattr(response, "stop_details", None)
        raise ClaudeRefusal(f"Claude declined the request ({getattr(details, 'category', 'unknown')})")
    return next((b.text for b in response.content if b.type == "text"), "")


# ── company metadata ─────────────────────────────────────────
# Everything the router is told about the data is read from the database, so it cannot drift
# from what is actually stored. Cached per data version: a new ingest refreshes it.

def _data_version():
    with db.get_engine().connect() as conn:
        return conn.execute(text("SELECT max(processed_at) FROM filings")).scalar()


@lru_cache(maxsize=2)
def _metadata(version):
    with db.get_engine().connect() as conn:
        fye = {t: m for t, m in conn.execute(text("SELECT ticker, fiscal_year_end_month FROM companies")) if m}
        # Segment line items reported since 2024 (older segments were reorganized away), latest first.
        segment_rows = conn.execute(text("""
            SELECT ticker, segment, label, bool_or(fiscal_period = 'Q' OR period_type = 'instant') AS quarterly,
                   max(period_end) AS latest
            FROM financial_facts_clean
            WHERE segment IS NOT NULL AND period_end >= '2024-01-01'
            GROUP BY ticker, segment, label
        """)).fetchall()
        note_rows = conn.execute(text("""
            SELECT statement_type, ticker, label, max(period_end) AS latest
            FROM financial_facts_clean
            WHERE segment IS NULL AND statement_type IN ('leases', 'backlog', 'ppe', 'commitments', 'product_revenue')
              AND period_end >= '2024-01-01'
            GROUP BY statement_type, ticker, label
        """)).fetchall()
        mapped = conn.execute(text("SELECT DISTINCT metric, ticker FROM metric_concepts")).fetchall()
    segments, segment_items = {}, {}
    for ticker, segment, label, quarterly, latest in sorted(segment_rows, key=lambda r: (r[0], r[4], r[1]), reverse=True):
        if segment not in segments.setdefault(ticker, []):
            segments[ticker].append(segment)
        item = segment_items.setdefault(ticker, {})
        item[label] = item.get(label, False) or quarterly
    notes = {}
    for statement_type, ticker, label, _ in note_rows:
        notes.setdefault(statement_type, {}).setdefault(label, set()).add(ticker)
    metric_tickers = {}
    for metric, ticker in mapped:
        metric_tickers.setdefault(metric, set()).add(ticker)
    no_facts = [t for t in config.TICKERS if t not in {ticker for _, ticker in mapped}]
    return {"no_facts": no_facts, "fye": fye, "segments": segments, "segment_items": segment_items, "notes": notes,
            "metric_tickers": metric_tickers}


def metadata():
    return _metadata(_data_version())


def fiscal_year_ends():
    return metadata()["fye"]


def segment_names():
    """{ticker: [segment, ...]} reported since 2024, latest first."""
    return metadata()["segments"]


def _company_lines():
    months = fiscal_year_ends()
    segments = segment_names()
    lines = []
    for c in config.COMPANIES:
        names = ", ".join((c.name, *c.aliases))
        fye = months.get(c.ticker)
        fy_note = "" if fye in (None, 12) else f"; fiscal year ends {date(2000, fye, 1):%B}"
        seg_note = f"; segments: {', '.join(segments[c.ticker])}" if segments.get(c.ticker) else ""
        lines.append(f"- {c.ticker}: {names} ({c.sector}{fy_note}{seg_note})")
    return "\n".join(lines)


def _tickers(tickers):
    """'all companies' or 'AMZN, D' / 'all except SPCX', whichever is shorter."""
    tickers = set(tickers)
    missing = [t for t in config.TICKERS if t not in tickers]
    if not missing:
        return "all companies"
    present = [t for t in config.TICKERS if t in tickers]
    return ", ".join(present) if len(present) <= len(missing) else f"all except {', '.join(missing)}"


def _metric_lines():
    covered = metadata()["metric_tickers"]
    return "\n".join(f"- {m.name}: {m.description} [{_tickers(covered.get(m.name, ()))}]"
                     for m in METRICS if covered.get(m.name))


def _segment_lines():
    lines = []
    for ticker in config.TICKERS:
        items = metadata()["segment_items"].get(ticker)
        if items:
            described = ", ".join(f'"{label}"' + ("" if quarterly else " (annual only)")
                                  for label, quarterly in sorted(items.items()))
            lines.append(f"- {ticker}: {described}")
    return "\n".join(lines)


_NOTE_TITLES = {
    "leases": "Leases",
    "backlog": "Backlog",
    "commitments": "Purchase commitments other than leases (each company defines its own total)",
}


_NOTE_LISTS = {  # disclosures itemised per company, listed as "<prefix>: <name>" labels
    "product_revenue": 'Revenue by product, service or customer class, labelled "Revenue by product: <name>" '
                       "(company level, so include_segments is not needed; put the label in sql_keywords)",
    "ppe": 'Gross property and equipment by asset class, labelled "Property and equipment, gross: <class>"',
}


def _note_lines():
    notes = metadata()["notes"]
    lines = []
    for statement_type, title in _NOTE_TITLES.items():
        for label, tickers in sorted(notes.get(statement_type, {}).items()):
            lines.append(f'- {title}: "{label}" [{_tickers(tickers)}]')
    for statement_type, title in _NOTE_LISTS.items():
        names = {}
        for label, tickers in notes.get(statement_type, {}).items():
            for t in tickers:
                names.setdefault(t, []).append(label.split(": ", 1)[-1])
        if names:
            lines.append(f"- {title}:")
            lines.extend(f"    {t}: {'; '.join(sorted(names[t]))}" for t in config.TICKERS if t in names)
    return "\n".join(lines)


# ── routing ──────────────────────────────────────────────────

ROUTER_SCHEMA = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "query_type": {"type": "string", "enum": ["quantitative", "qualitative", "both"]},
            "tickers": {"type": "array", "items": {"type": "string", "enum": config.TICKERS}},
            "metrics": {"type": "array", "items": {"type": "string", "enum": METRIC_NAMES}},
            "sql_keywords": {"type": "array", "items": {"type": "string"}},
            "period_granularity": {"type": "string", "enum": ["quarterly", "annual", "any"]},
            "include_segments": {"type": "boolean"},
            "segment_filter": {"type": "array", "items": {"type": "string"}},
            "date_start": {"type": "string"},
            "date_end": {"type": "string"},
            "narrative_search_query": {"type": "string"},
        },
        "required": ["query_type", "tickers", "metrics", "sql_keywords", "period_granularity", "include_segments",
                     "segment_filter", "date_start", "date_end", "narrative_search_query"],
        "additionalProperties": False,
    },
}

ROUTER_PROMPT = """Analyze this question about SEC filings and extract search parameters.

Question: {question}

Companies in the database:
{companies}

Financial facts come from the balance sheet, income statement, cash flow statement and a few
note disclosures. Each fact is tagged with its exact period: a discrete fiscal quarter, a full
fiscal year, or a balance-sheet date. There are two ways to select them, and both can be used:

1. Canonical metrics. One name for the same line item at every company, whatever each company
   calls it. Always use these when the question is about one of them [availability in brackets]:
{metrics}

2. Label keywords (sql_keywords), for line items that are not a canonical metric. They are matched
   against each company's own line-item labels, for example "Technology and infrastructure",
   "General and administrative", "Accrued capital expenditures", "Repurchases of common stock",
   "Deferred revenue", "Marketable securities", "Dividends paid".

Note disclosures stored as line items (reach them through the metric of the same meaning if there
is one, otherwise put the quoted label, or a distinctive part of it, in sql_keywords):
{notes}
"Leases not yet commenced" is the forward build-out pipeline: total future payments on signed,
mostly data-center, leases that have not started. Right-of-use assets obtained are the leased
capacity added in a period, which cash capex does not include. For questions about total
infrastructure spending, commitments or the data-center pipeline, add the lease and backlog
metrics next to capex.

Business-segment line items (only searched when include_segments is true; put the quoted labels
in sql_keywords). What each company reports:
{segments}

Filing text and filing tables are searched together by narrative_search_query. The tables hold
figures that are not stored facts: operating statistics (electricity sales in kWh by customer class,
generation capacity, customer counts), maturity and commitment schedules, exposure to joint ventures,
debt listings, share repurchases. These companies have no stored facts at all, only text and tables,
so every question about their figures needs the text search: {no_facts}.

Fields:
- query_type: "quantitative" if the stored facts described above cover the question, "qualitative" for
  risks/strategy/narrative and for figures that are only in filing tables, "both" for combined questions or
  when unsure whether a figure is a stored fact.
- tickers: every company the question mentions, mapped to its ticker. Empty list if none (searches all).
- metrics: the canonical metrics the question needs; [] if none apply.
- sql_keywords: 0-5 phrases that would match line-item labels via SQL ILIKE, for anything the metrics
  do not cover. No apostrophes. [] if the metrics cover the question.
- period_granularity: "quarterly" if the question is about quarters or quarterly trends, "annual" if about
  years or fiscal years, otherwise "any".
- include_segments: true if the question is about a business segment or asks for a segment breakdown;
  otherwise false (company totals only).
- segment_filter: when the question singles out particular segments, their exact names from the company list
  above (e.g. ["AWS"] for Amazon Web Services); [] for every segment. Company totals are always included.
- date_start / date_end: YYYY-MM-DD bounds on the period end date if the question implies a time window
  (e.g. "last 2 years"), else "". Today is {today}. For a company with a non-calendar fiscal year, a quarter
  or year like "Q2 2025" is ambiguous: make the window cover both the fiscal and the calendar reading
  (Microsoft fiscal Q2 2025 is Oct-Dec 2024; calendar Q2 2025 is Apr-Jun 2025). The window also limits
  which filings' text is searched.
  The newest reported period is already months old, so for a change over "the last N years" or "the last N
  months" set date_start eight months earlier than today minus N, to include the balance at the start of the span.
- narrative_search_query: a concise query for searching filing text and tables by meaning and by exact terms:
  name the company, the subject in the filings' own vocabulary, any specific names or codes from the question,
  and the period if the question has one. "" if purely quantitative."""

_FALLBACK_ANALYSIS = {"query_type": "both", "tickers": [], "metrics": ["revenue", "net_income"], "sql_keywords": [],
                      "period_granularity": "any", "include_segments": False, "segment_filter": [],
                      "date_start": "", "date_end": ""}


def analyze_query(question):
    prompt = ROUTER_PROMPT.format(question=question, companies=_company_lines(), metrics=_metric_lines(),
                                  notes=_note_lines(), segments=_segment_lines(), today=date.today().isoformat(),
                                  no_facts=", ".join(metadata()["no_facts"]) or "none")
    try:
        analysis = json.loads(call_claude(prompt, max_tokens=4000, effort="low", output_format=ROUTER_SCHEMA))
    except (json.JSONDecodeError, ClaudeRefusal, anthropic.APIError) as e:
        print(f"⚠ Query analysis failed ({e}); using defaults")
        analysis = {**_FALLBACK_ANALYSIS, "narrative_search_query": question}
    analysis["sql_keywords"] = [k.replace("'", "").replace("’", "") for k in analysis["sql_keywords"]]
    return analysis


# ── retrieval: financial facts ───────────────────────────────

_GRANULARITY_FILTER = {
    "quarterly": "fiscal_period IN ('Q', 'instant')",
    "annual": "(fiscal_period = 'FY' OR (fiscal_period = 'instant' AND fiscal_quarter = 4))",
    "any": "fiscal_period IN ('Q', 'FY', 'instant')",  # YTD/TTM totals excluded: they read as quarters
}


def search_financial_facts(keywords, tickers=None, date_start="", date_end="", granularity="any", limit=20,
                           segments=False, segment_filter=()):
    """Keyword search over financial_facts_clean, balanced per ticker.

    segments=False searches company totals only; True also searches business-segment facts,
    restricted to `segment_filter` names (substring match) when given.
    """
    if not keywords:
        return pd.DataFrame()
    params, conditions = {}, []
    for i, kw in enumerate(keywords[:8]):
        # DB labels use U+2019 apostrophes; strip both sides so "stockholders" matches "stockholders’".
        conditions.append(f"(REPLACE(REPLACE(label, E'\\u2019', ''), '''', '') ILIKE :kw{i} "
                          f"OR concept ILIKE :kw{i} OR reported_concept ILIKE :kw{i})")
        # Words in order with anything between, so "Purchases of property and equipment" also
        # matches "Purchases of property, plant, and equipment".
        params[f"kw{i}"] = "%" + "%".join(kw.split()) + "%"
    where = [f"({' OR '.join(conditions)})", _GRANULARITY_FILTER.get(granularity, _GRANULARITY_FILTER["any"])]
    if not segments:
        where.append("segment IS NULL")
    elif segment_filter:
        names = [f"segment ILIKE :seg{i}" for i in range(len(segment_filter))]
        where.append(f"(segment IS NULL OR {' OR '.join(names)})")
        params.update({f"seg{i}": f"%{name}%" for i, name in enumerate(segment_filter)})
    if date_start:
        where.append("period_end >= :date_start")
        params["date_start"] = date_start
    if date_end:
        where.append("period_end <= :date_end")
        params["date_end"] = date_end
    # Breadth first: the latest value of every matching line item, then the next-latest, ...
    # (sorting by label alone let alphabetically early labels crowd out e.g. capex). A line
    # item is its series concept, so one whose label wording changed is still one item.
    sql = f"""
        SELECT ticker, fiscal_year, fiscal_quarter, fiscal_period, period_start, period_end,
               statement_type, label, segment, value, unit, is_derived, filing_type, filing_date
        FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY concept, segment, unit, fiscal_period
                                         ORDER BY period_end DESC) AS rn
            FROM financial_facts_clean
            WHERE {' AND '.join(where)} AND ticker = :ticker
        ) ranked
        ORDER BY rn, label, segment
        LIMIT :limit
    """
    per_ticker = limit * 3 if (date_start or date_end) else limit
    if segments:  # each segment repeats every line item
        per_ticker *= 2 if segment_filter else 3
    frames = []
    with db.get_engine().connect() as conn:
        for ticker in (tickers or config.TICKERS):
            df = pd.read_sql(text(sql), conn, params={**params, "ticker": ticker, "limit": per_ticker})
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if not tickers:  # "all companies": keep the overall result size bounded
        out = out.groupby("ticker", group_keys=False).head(max(5, limit // 2))
    return out.sort_values(["ticker", "label", "segment", "period_end"], ascending=[True, True, True, False],
                           na_position="first").reset_index(drop=True)


_METRIC_SQL = """
    SELECT metric, ticker, fiscal_year, fiscal_quarter, fiscal_period, period_start, period_end,
           statement_type, label, segment, value, unit, is_derived, filing_type, filing_date
    FROM (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY ticker, metric, fiscal_period ORDER BY period_end DESC) AS rn
        FROM financial_metrics
        WHERE metric = ANY(:metrics) AND ticker = ANY(:tickers) AND {where}
    ) ranked
    WHERE rn <= :periods
    ORDER BY ticker, metric, period_end DESC
"""


def search_metrics(metrics, tickers=None, date_start="", date_end="", granularity="any", periods=None):
    """Canonical metrics (see metrics.py) per company and period, newest first.

    Unlike the keyword search this cannot miss a company because of label wording, and it
    returns a time series: the latest `periods` values per company, metric and period type
    (default 12 quarters / 6 years, or everything inside a date window).
    """
    if not metrics:
        return pd.DataFrame()
    where, params = [_GRANULARITY_FILTER.get(granularity, _GRANULARITY_FILTER["any"])], {}
    if date_start:
        where.append("period_end >= :date_start")
        params["date_start"] = date_start
    if date_end:
        where.append("period_end <= :date_end")
        params["date_end"] = date_end
    if periods is None:
        periods = 40 if (date_start or date_end) else {"quarterly": 12, "annual": 6}.get(granularity, 8)
        if not tickers:  # all companies: keep the context bounded
            periods = min(periods, 8)
    params.update(metrics=list(metrics), tickers=list(tickers or config.TICKERS), periods=periods)
    with db.get_engine().connect() as conn:
        return pd.read_sql(text(_METRIC_SQL.format(where=" AND ".join(where))), conn, params=params)


def search_facts(metrics, keywords, tickers=None, date_start="", date_end="", granularity="any", limit=20,
                 segments=False, segment_filter=()):
    """Metric rows first, then keyword matches that are not already among them."""
    by_metric = search_metrics(metrics, tickers, date_start, date_end, granularity)
    by_keyword = search_financial_facts(keywords, tickers, date_start, date_end, granularity, limit,
                                        segments=segments, segment_filter=segment_filter)
    frames = [f for f in (by_metric, by_keyword) if not f.empty]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    if "metric" not in out.columns:
        out["metric"] = None
    out = out.drop_duplicates(["ticker", "label", "segment", "fiscal_period", "period_start", "period_end"])
    return out.sort_values(["ticker", "metric", "label", "segment", "period_end"],
                           ascending=[True, True, True, True, False], na_position="last").reset_index(drop=True)


# ── retrieval: filing text and tables ────────────────────────
# Four steps, each covering a weakness of the one before (evals/retrieval.json has the numbers):
#   1. vector search over context line + chunk: meaning, in any wording;
#   2. BM25 over the same text: exact names, codes and amounts ("765-kV", "DDTL 3.0") that
#      embeddings blur;
#   3. reciprocal rank fusion, which merges the two lists by rank as their scores do not compare;
#   4. a cross-encoder reranks the fused candidates, reading question and chunk together.

CANDIDATES = 50  # per search and per company
# Reranker score below which a passage is taken not to answer the question. On evals/retrieval.json
# the right passage never scores under 0.59; the best hit in the wrong company's filings has a median of 0.44.
MIN_RELEVANCE = 0.45

_DENSE_SQL = """
    SELECT id, 1 - (embedding <=> CAST(:q AS vector)) AS similarity
    FROM document_chunks
    WHERE embedding IS NOT NULL {filters}
    ORDER BY embedding <=> CAST(:q AS vector)
    LIMIT :n
"""

# BM25 with k1 = 1.2, b = 0.75. Lexemes found in most chunks ("fiscal", "year") are scored but
# do not select candidates, unless the query has nothing rarer.
_LEXICAL_SQL = """
    WITH corpus AS (SELECT n_chunks::float AS n, avg_length FROM chunk_corpus),
    terms AS (
        SELECT lexeme, ln(1 + (n - ndoc + 0.5) / (ndoc + 0.5)) AS idf
        FROM unnest(tsvector_to_array(to_tsvector('english', :query))) AS t(lexeme)
        JOIN chunk_lexemes USING (lexeme), corpus
    ),
    hits AS MATERIALIZED (
        SELECT id, tsv, length(chunk_text) AS len FROM document_chunks
        WHERE tsv @@ (SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery FROM terms
                      WHERE idf >= least(:min_idf, (SELECT max(idf) FROM terms))) {filters}
    )
    SELECT id, sum(idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / avg_length))) AS score
    FROM hits CROSS JOIN LATERAL unnest(tsv) AS u(lexeme, positions, weights)
    JOIN terms USING (lexeme)
    CROSS JOIN LATERAL (SELECT coalesce(cardinality(positions), 1)::float AS tf) AS x, corpus
    GROUP BY id ORDER BY score DESC LIMIT :n
"""

_CHUNK_SQL = """
    SELECT id, ticker, filing_type, filing_date, kind, section, context, chunk_text
    FROM document_chunks WHERE id = ANY(:ids)
"""

# A period that ends inside the requested window is reported in a filing made up to about
# this long afterwards (10-Ks are due 60-90 days after year end).
_FILING_LAG = timedelta(days=100)


def fuse(*rankings, k=60):
    """Reciprocal rank fusion: {id: score} from ranked id lists."""
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            scores[i] = scores.get(i, 0) + 1 / (k + rank + 1)
    return scores


def _passage_key(chunk, kind="text"):
    """Same passage, ignoring whitespace, punctuation and numbers that change between filings.
    Two tables with the same row labels are different periods, so a table keeps its numbers."""
    if kind == "table":
        return _exact_key(chunk)
    letters = re.sub(r"[^a-z]+", "", chunk.lower())
    return letters.removeprefix("tableofcontents")[:160]


def _exact_key(chunk):
    return re.sub(r"[^a-z0-9]+", "", chunk.lower()).removeprefix("tableofcontents")


def _keep_one(df, key, order, ascending):
    """One row per key: the first under `order`, with the group's filing span."""
    df = df.assign(_key=key)
    grouped = df.groupby("_key")
    stats = grouped.agg(first_filed=("first_filed", "min"), last_filed=("last_filed", "max"),
                        _filings=("_filings", lambda sets: frozenset().union(*sets)))
    kept = df.sort_values(order, ascending=ascending, kind="stable").drop_duplicates("_key")
    return kept.drop(columns=["first_filed", "last_filed", "_filings"]).join(stats, on="_key").drop(columns="_key")


def collapse_repeats(df, keep="latest", by="relevance"):
    """One row per distinct passage.

    Risk factors and accounting policies are repeated nearly verbatim in every filing, so the
    best matches for a query are often one paragraph from eight filings. Verbatim repeats
    become one row from the latest (or earliest) filing that carries them. Passages that differ
    only in their numbers ("AWS sales increased 20%" / "28%") are the same paragraph about
    different periods: the most relevant one is kept, not the latest, because the question
    may be about an earlier period (keep="earliest" takes the first filed, as before).
    `repeats` counts the other retrieved filings with the passage; `first_filed` / `last_filed`
    give their span.
    """
    if df.empty:
        return df.assign(repeats=pd.Series(dtype=int), first_filed=None, last_filed=None)
    kind = df["kind"] if "kind" in df else pd.Series("text", index=df.index)
    df = df.assign(kind=kind, first_filed=df["filing_date"], last_filed=df["filing_date"],
                   _filings=[frozenset([d]) for d in df["filing_date"]])
    newest_first = ["filing_date", by], [keep != "latest", False]
    best = df.groupby(df["ticker"] + df["chunk_text"].map(_exact_key))[by].transform("max")
    df = _keep_one(df.assign(**{by: best}), df["ticker"] + df["chunk_text"].map(_exact_key), *newest_first)
    key = df["ticker"] + pd.Series([_passage_key(c, k) for c, k in zip(df["chunk_text"], df["kind"])], index=df.index)
    df = _keep_one(df, key, *(([by, "filing_date"], [False, False]) if keep == "latest" else newest_first))
    return df.assign(repeats=df["_filings"].map(len) - 1).drop(columns="_filings")


def _candidates(conn, query_text, vector, filters, params, n):
    """Fused dense + BM25 candidates: chunk rows with similarity and fused score, best first."""
    dense = conn.execute(text(_DENSE_SQL.format(filters=filters)), {**params, "q": vector, "n": n}).fetchall()
    # Without a company filter, skip more of the common terms: the whole corpus is scored otherwise.
    lexical = conn.execute(text(_LEXICAL_SQL.format(filters=filters)),
                           {**params, "query": query_text, "min_idf": 1.0 if "tickers" in params else 2.0,
                            "n": n}).fetchall()
    fused = fuse([r[0] for r in dense], [r[0] for r in lexical])
    if not fused:
        return pd.DataFrame()
    rows = pd.read_sql(text(_CHUNK_SQL), conn, params={"ids": list(fused)})
    rows["similarity"] = rows["id"].map(dict(dense))
    rows["relevance"] = rows["id"].map(fused)
    return rows.sort_values("relevance", ascending=False)


def _score_relevance(query_text, df):
    """Replace the fused score with the reranker's relevance (0-1); keep it if reranking is off or fails."""
    if config.RERANK_MODEL:
        try:
            scores = rerank(query_text, [chunk_input(c, t) for c, t in zip(df["context"], df["chunk_text"])])
            return df.assign(relevance=scores), True
        except Exception as e:
            print(f"⚠ Reranking failed ({e}); using the fused order")
    return df.assign(relevance=df["relevance"] / df["relevance"].max()), False


def search_narrative(query_text, tickers=None, limit=8, min_relevance=MIN_RELEVANCE, date_start="", date_end="",
                     keep="latest", recency_weight=0.01, kinds=None):
    """Hybrid search over filing text and tables, one row per distinct passage.

    With several tickers, each gets its own share of results. date_start / date_end bound the
    reporting period (YYYY-MM-DD), like the fact search. kinds restricts the results to
    ("text",) or ("table",). Repeated passages are collapsed (see collapse_repeats;
    keep="earliest" shows when something was first said). Among passages of similar relevance
    newer filings rank first: `recency_weight` is the relevance given up per year of age.
    """
    if not query_text:
        return pd.DataFrame()
    vector = to_pgvector(embed_query(query_text))
    groups = [[t] for t in tickers] if tickers and len(tickers) > 1 else [tickers or []]
    per_group = max(2, math.ceil(limit / len(groups)))
    filters, base = "", {}
    if date_start:
        filters += " AND filing_date >= :date_start"
        base["date_start"] = date_start
    if date_end:
        filters += " AND filing_date <= :date_end"
        base["date_end"] = date.fromisoformat(date_end) + _FILING_LAG
    if kinds:
        filters += " AND kind = ANY(:kinds)"
        base["kinds"] = list(kinds)
    frames = []
    with db.get_engine().connect() as conn:
        # HNSW + iterative scan keeps returning candidates until the filters are satisfied.
        conn.execute(text("SET LOCAL hnsw.ef_search = 200"))
        conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        for group in groups:
            params = {**base, "tickers": list(group)} if group else base
            found = _candidates(conn, query_text, vector, filters + (" AND ticker = ANY(:tickers)" if group else ""),
                                params, CANDIDATES)
            if found.empty:
                continue
            found, reranked = _score_relevance(query_text, found)
            if reranked:
                found = found[found["relevance"] >= min_relevance]
            frames.append(_rank(collapse_repeats(found, keep), recency_weight).head(per_group))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    return _rank(pd.concat(frames, ignore_index=True), recency_weight).drop(columns="id").reset_index(drop=True)


def _rank(df, recency_weight):
    if df.empty:
        return df
    age_years = (pd.Timestamp(date.today()) - pd.to_datetime(df["filing_date"])).dt.days / 365.25
    return df.assign(_score=df["relevance"] - recency_weight * age_years).sort_values(
        "_score", ascending=False).drop(columns="_score")


# ── synthesis ────────────────────────────────────────────────

def format_value(value, unit):
    v = float(value)
    if unit == "USD_millions":
        return f"${v:,.0f}M"
    if unit == "USD_per_share":
        return f"${v:,.2f}/share"
    if unit == "shares":
        return f"{v:,.0f} shares"
    return f"{v:,.4g} {unit}"


def format_period(row):
    fy, fq, fp = row["fiscal_year"], row["fiscal_quarter"], row["fiscal_period"]
    if fp == "instant":
        return f"as of {row['period_end']} (end of FY{fy} Q{int(fq)})"
    name = f"FY{fy}" if fp == "FY" else f"FY{fy} Q{int(fq)}"
    return f"{name}, {row['period_start']} to {row['period_end']}"


def build_context(data):
    parts = []
    fin = data.get("financial_data")
    if fin is not None and not fin.empty:
        parts.append("# Financial Data\n")
        for ticker, rows in fin.groupby("ticker", sort=True):
            parts.append(f"\n## {ticker}\n")
            for _, r in rows.iterrows():
                derived = " [derived: full-period total minus year-to-date]" if r["is_derived"] else ""
                segment = f" [segment: {r['segment']}]" if isinstance(r.get("segment"), str) else ""
                metric = f" (metric: {r['metric']})" if isinstance(r.get("metric"), str) else ""
                parts.append(f"- {r['label']}{metric}{segment}: {format_value(r['value'], r['unit'])} — {format_period(r)} "
                             f"[latest reported in {r['filing_type']} filed {r['filing_date']}]{derived}\n")
    nar = data.get("narrative_data")
    if nar is not None and not nar.empty:
        parts.append("\n# Filing Text and Tables\n")
        for _, r in nar.iterrows():
            repeated = ""
            if r.get("repeats", 0):
                repeated = (f"; the same passage is in {int(r['repeats'])} other retrieved filing(s), "
                            f"from {r['first_filed']} to {r['last_filed']}")
            table = "table; " if r["kind"] == "table" else ""
            parts.append(f"\n## {r['context'] or r['ticker']} ({table}filed {r['filing_date']}{repeated})"
                         f"\n\n{r['chunk_text']}\n")
    return "".join(parts)


SYNTHESIS_PROMPT = """You are a financial analyst assistant. Answer the question using ONLY the data below, retrieved from SEC filings.

Question: {question}

Fiscal years: {fiscal_note}. Quarter labels (e.g. "FY2025 Q2") are fiscal quarters; the calendar dates are given with each value.
Values marked "derived" were computed from reported figures (e.g. Q4 = full year minus nine months) because the filing does not report that quarter on its own. Both figures are taken from the same reporting basis; if a later filing restated the full year, the derived quarter stays on the earlier basis, so four quarters need not sum to a restated annual total.
A value marked with a metric name is the same line item at every company, whatever its label; definitions can still differ slightly (noted in the label).
"Remaining performance obligations" is contracted revenue not yet recognized (backlog) at that date. "Property and equipment, gross" values are at cost before depreciation; construction in progress / assets not yet in service is capital spent on capacity that is not yet operating. Purchase-commitment totals follow each company's own definition and are not comparable across companies.
Each value is the most recently reported figure for its period, so restatements win; the cited filing is often a later one that shows the period as a prior-year comparative. That is expected, not an inconsistency.
Values marked with a segment belong to that business segment only; unmarked values are company totals. Segment capex can include assets acquired under finance leases, so it need not sum to the cash capex line.
"Revenue by product" items are the company's own breakdown; items can nest (NVIDIA's Hyperscale is part of Data Center), so do not add them up unless they are clearly separate.
"Leases not yet commenced" is the total undiscounted payments over the full term (often 15-20 years) of leases signed but not started as of that date: a measure of committed future capacity, not spending in any one period. "Right-of-use assets obtained for new leases" is leased capacity added in the period, which the cash capex line does not include.

Retrieved data:
{context}

Instructions:
- Give a clear, concise answer that cites specific numbers, periods and filings.
- When comparing companies, use a compact table and note differing fiscal calendars.
- If the data does not fully answer the question, say what is missing.
- Filing tables are given as rows of cells separated by "|", under the filing's own header rows. Match each value
  to its column by position before using it, and take the units from the table. If the columns cannot be matched
  with confidence, say so rather than guess. Where a stored fact and a table disagree, prefer the fact.
- A passage noted as repeated in other filings is standing language; say since when it has appeared
  if that matters to the question, and prefer the dated, specific passages for what changed.
- Do not use information that is not in the data."""


def synthesize_answer(question, data):
    context = build_context(data)
    if not context.strip():
        return "No relevant data found to answer this question."
    months = fiscal_year_ends()
    odd = [f"{t} ends in {date(2000, m, 1):%B}" for t, m in sorted(months.items()) if m != 12]
    fiscal_note = "calendar year unless noted" + (f" ({'; '.join(odd)})" if odd else "")
    try:
        return call_claude(SYNTHESIS_PROMPT.format(question=question, fiscal_note=fiscal_note, context=context),
                           max_tokens=16000)
    except ClaudeRefusal as e:
        return f"⚠ {e}"


# ── entry points ─────────────────────────────────────────────

def query_edgar(question, max_financial_results=20, max_narrative_results=8, synthesize=True, verbose=True):
    """Route a question, retrieve facts and/or narrative, and optionally synthesize an answer."""
    log = print if verbose else (lambda *a, **k: None)
    log(f"\n{'=' * 60}\nQUERY: {question}\n{'=' * 60}")
    a = analyze_query(question)
    log(f"\nQuery type: {a['query_type']}\nTickers: {a['tickers'] or 'all'}\nMetrics: {a.get('metrics') or []}"
        f"\nSQL keywords: {a['sql_keywords']}"
        f"\nGranularity: {a['period_granularity']}" + (f"\nSegments: {', '.join(a.get('segment_filter') or []) or 'all'}" if a.get("include_segments") else ""))
    if a["date_start"] or a["date_end"]:
        log(f"Date range: {a['date_start'] or '…'} to {a['date_end'] or '…'}")
    if a["narrative_search_query"]:
        log(f"Narrative query: {a['narrative_search_query']}")

    results = {"analysis": a}
    if a["query_type"] in ("quantitative", "both"):
        log("\n🔢 Searching financial facts...")
        results["financial_data"] = search_facts(
            a.get("metrics") or [], a["sql_keywords"], a["tickers"], a["date_start"], a["date_end"],
            a["period_granularity"], max_financial_results, segments=a.get("include_segments", False),
            segment_filter=a.get("segment_filter") or ())
        log(f"   Found {len(results['financial_data'])} financial facts")
    # A question routed to the facts alone still goes to the text when the facts have nothing for it.
    missed = a["query_type"] == "quantitative" and results["financial_data"].empty
    if a["query_type"] in ("qualitative", "both") or missed:
        log("\n📄 Searching filing text and tables...")
        results["narrative_data"] = search_narrative(a["narrative_search_query"] or question, a["tickers"],
                                                     max_narrative_results, date_start=a["date_start"],
                                                     date_end=a["date_end"])
        found = results["narrative_data"]
        log(f"   Found {len(found)} relevant passages" +
            (f", {int((found['kind'] == 'table').sum())} of them tables" if not found.empty else ""))
    if synthesize:
        log("\n🤖 Synthesizing answer with Claude...")
        results["answer"] = synthesize_answer(question, results)
    return results


def ask(question, **kwargs):
    """Simple interface: ask a question, print the answer, return the full result."""
    result = query_edgar(question, synthesize=True, **kwargs)
    print(f"\n{'=' * 60}\nANSWER\n{'=' * 60}\n{result['answer']}\n")
    return result
