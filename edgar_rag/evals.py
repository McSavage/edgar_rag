"""Golden questions: score the data, the retrieval and the answers instead of eyeballing them.

    python -m edgar_rag eval                    # data level: stored values only (no API calls)
    python -m edgar_rag eval --level retrieval  # + routing and retrieval (Claude router, Voyage)
    python -m edgar_rag eval --level answer     # + the synthesized answer (one more Claude call each)
    python -m edgar_rag eval --level search     # text and table search alone, on evals/retrieval.json (Voyage only)
    python -m edgar_rag eval --ids amzn-capex-quarters msft-ic-fy23-q4

Cases live in evals/golden.json. Each may carry:
  facts     values that must be in the database, and (retrieval level) among the retrieved facts:
            {ticker, metric | label [, segment], fiscal_period, period_end, value [, tolerance]}
  route     what the router must extract: tickers / metrics (must include these), granularity,
            include_segments
  narrative what the retrieved passages must show: tickers that must appear, phrases that must
            occur (any passage), filed_after (at least one passage from a filing on or after it)
  answer    groups of alternatives; the answer must contain one alternative from every group

Levels build on each other, so a failure is attributed to the first stage that breaks:
wrong data, then wrong routing, then missed retrieval, then a wrong answer.

The search level stands apart: it measures recall rather than pass/fail, on 182 cases in
evals/retrieval.json. Each was written by Claude from one sampled passage or table (a question in
an analyst's words, and a terse keyword query), with a verbatim quote as the answer key: a result
counts if a retrieved chunk of that company contains the quote, whichever filing it is from. A
passage that answers the question in other words is counted as a miss, so the figures are for
comparing versions of the search, not absolute quality.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
from sqlalchemy import text

from . import config, db

GOLDEN_PATH = config.PROJECT_ROOT / "evals" / "golden.json"
RETRIEVAL_PATH = config.PROJECT_ROOT / "evals" / "retrieval.json"
LEVELS = ("data", "retrieval", "answer", "search")


def load_cases(ids=None):
    cases = json.loads(GOLDEN_PATH.read_text())
    if ids:
        unknown = set(ids) - {c["id"] for c in cases}
        if unknown:
            raise SystemExit(f"Unknown case id(s): {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c["id"] in ids]
    return cases


def _close(actual, expected, tolerance):
    return actual is not None and abs(float(actual) - expected) <= tolerance


def _stored_value(conn, fact):
    """The database's value for an expected fact, or None."""
    params = {"t": fact["ticker"], "p": fact["fiscal_period"], "e": fact["period_end"]}
    if "metric" in fact:
        sql = ("SELECT value FROM financial_metrics WHERE ticker = :t AND metric = :m "
               "AND fiscal_period = :p AND period_end = :e")
        params["m"] = fact["metric"]
    else:
        sql = ("SELECT value FROM financial_facts_clean WHERE ticker = :t AND label ILIKE :l "
               "AND fiscal_period = :p AND period_end = :e AND segment IS NOT DISTINCT FROM :s")
        params.update(l=fact["label"], s=fact.get("segment"))
    return conn.execute(text(sql + " LIMIT 1"), params).scalar()


def check_data(case):
    """Failures (strings) for the case's expected facts against the stored data."""
    failures = []
    with db.get_engine().connect() as conn:
        for fact in case.get("facts", []):
            actual = _stored_value(conn, fact)
            if not _close(actual, fact["value"], fact.get("tolerance", 0.5)):
                failures.append(f"{_describe(fact)}: expected {fact['value']:,}, database has "
                                f"{'nothing' if actual is None else format(float(actual), ',')}")
    return failures


def _describe(fact):
    what = fact.get("metric") or fact["label"]
    segment = f" [{fact['segment']}]" if fact.get("segment") else ""
    return f"{fact['ticker']} {what}{segment} {fact['fiscal_period']} to {fact['period_end']}"


def check_route(case, analysis):
    want, failures = case.get("route", {}), []
    for field in ("tickers", "metrics"):
        missing = set(want.get(field, [])) - set(analysis.get(field) or [])
        if missing:
            failures.append(f"router {field}: missing {sorted(missing)} (got {analysis.get(field)})")
    if "granularity" in want and analysis["period_granularity"] != want["granularity"]:
        failures.append(f"router granularity: {analysis['period_granularity']}, expected {want['granularity']}")
    if "include_segments" in want and bool(analysis.get("include_segments")) != want["include_segments"]:
        failures.append(f"router include_segments: expected {want['include_segments']}")
    return failures


def check_retrieved_facts(case, frame):
    failures = []
    for fact in case.get("facts", []):
        found = False
        if frame is not None and not frame.empty:
            rows = frame[(frame["ticker"] == fact["ticker"]) & (frame["fiscal_period"] == fact["fiscal_period"])
                         & (frame["period_end"].astype(str) == fact["period_end"])]
            found = any(_close(v, fact["value"], fact.get("tolerance", 0.5)) for v in rows["value"])
        if not found:
            failures.append(f"not retrieved: {_describe(fact)} = {fact['value']:,}")
    return failures


def check_narrative(case, frame):
    want = case.get("narrative")
    if not want:
        return []
    if frame is None or frame.empty:
        return ["no narrative passages retrieved"]
    failures = []
    missing = set(want.get("tickers", [])) - set(frame["ticker"])
    if missing:
        failures.append(f"no passage for {sorted(missing)}")
    text_ = " ".join(frame["chunk_text"]).lower()
    for phrase in want.get("phrases", []):
        if phrase.lower() not in text_:
            failures.append(f"no passage mentions \"{phrase}\"")
    if "filed_after" in want and max(frame["filing_date"]) < date.fromisoformat(want["filed_after"]):
        failures.append(f"newest passage is from {max(frame['filing_date'])}, expected one from "
                        f"{want['filed_after']} or later")
    return failures


def check_answer(case, answer):
    plain = re.sub(r"[,$*]", "", answer or "").lower()
    failures = []
    for group in case.get("answer", []):
        if not any(re.sub(r"[,$*]", "", alt).lower() in plain for alt in group):
            failures.append(f"answer lacks any of {group}")
    return failures


def _plain(text_):
    return re.sub(r"[^a-z0-9]+", "", text_.lower())


def run_search(ids=None, depth=20):
    """Recall of search_narrative on evals/retrieval.json, by kind of passage and style of query."""
    from .query import search_narrative
    cases = [c for c in json.loads(RETRIEVAL_PATH.read_text()) if not ids or c["id"] in ids]
    jobs = [(c, style) for c in cases for style in ("question", "keywords")]

    def rank(job):
        case, style = job
        found = search_narrative(case[style], case["tickers"], limit=depth, min_relevance=0)
        quote = _plain(case["quote"])
        return next((i + 1 for i, t in enumerate(found.get("chunk_text", [])) if quote in _plain(t)), None)

    with ThreadPoolExecutor(4) as pool:
        ranks = list(pool.map(rank, jobs))
    df = pd.DataFrame({"kind": [c["kind"] for c, _ in jobs], "query": [s for _, s in jobs],
                       "rank": pd.array(ranks, dtype="Float64")})

    def summary(g):
        r = g["rank"].astype(float)
        return pd.Series({"cases": len(g), "recall@5": (r <= 5).mean(), "recall@10": (r <= 10).mean(),
                          "recall@20": (r <= 20).mean(), "MRR": (1 / r).fillna(0).mean()})

    table = pd.concat([pd.DataFrame([summary(g).rename(f"{k[0]} / {k[1]}") for k, g in df.groupby(["kind", "query"])]),
                       pd.DataFrame([summary(df).rename("all")])])
    print(table.round(3).astype({"cases": int}).to_string())
    missed = [f"  {c['id']} ({s}): {c[s]}" for (c, s), r in zip(jobs, ranks) if r is None]
    if missed:
        print(f"\nNot in the top {depth}:\n" + "\n".join(missed))
    return table


def run(level="data", ids=None):
    """Run the golden cases up to `level`. Prints a line per case; returns the number that failed."""
    if level not in LEVELS:
        raise SystemExit(f"level must be one of {LEVELS}")
    if level == "search":
        run_search(ids)
        return 0
    cases, failed, rows = load_cases(ids), 0, []
    for case in cases:
        failures = check_data(case)
        if level != "data":
            from .query import query_edgar
            result = query_edgar(case["question"], synthesize=(level == "answer"), verbose=False)
            failures += check_route(case, result["analysis"])
            failures += check_retrieved_facts(case, result.get("financial_data"))
            failures += check_narrative(case, result.get("narrative_data"))
            if level == "answer":
                failures += check_answer(case, result.get("answer"))
        failed += bool(failures)
        rows.append({"case": case["id"], "result": "pass" if not failures else "FAIL"})
        print(f"{'✓' if not failures else '✗'} {case['id']}: {case['question']}")
        for f in failures:
            print(f"      {f}")
    print(f"\n{len(cases) - failed} of {len(cases)} cases pass at level '{level}'")
    return failed
