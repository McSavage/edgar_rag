# EDGAR Financial RAG System

A hybrid Retrieval-Augmented Generation (RAG) system for analyzing SEC filings using natural language queries. The system combines structured financial data (XBRL) with narrative content embeddings to provide comprehensive answers about company financials, risks, strategies, and business context.

## 🎯 Overview

This is a work in progress. The original intent of this project was to support my interest in calculating LCOC - Levelised Cost Of Compute - $/PFLOP-hours for a datacenter. I wasn't optimistic that SEC filings would provide a lot of useful information for that. RAG usefulness is improving. You can see the quality of the results in the `edgar_rag_use_cases` notebook. I expect to iterate on this a few more times. I thought the exercise of building the data pipeline and infrastructure would be useful in itself.

This system provides a natural language interface to analyze SEC filings (10-K and 10-Q reports) for the hyperscalers, an AI cloud provider, an AI lab, the leading AI chip supplier, a launch/satellite company, independent power producers and regulated utilities. It intelligently routes queries to either structured financial databases or a hybrid search over filing text and tables depending on the question type, then synthesizes coherent answers using Claude.

**Current Data Coverage:**

- **Companies:** Amazon (AMZN), Alphabet (GOOGL), Meta (META), Microsoft (MSFT), Oracle (ORCL), CoreWeave (CRWV), Anthropic (ANT), NVIDIA (NVDA), SpaceX (SPCX); power producers Constellation Energy (CEG), Vistra (VST), Talen Energy (TLN); regulated utilities Dominion Energy (D), American Electric Power (AEP), Exelon (EXC)
- **Time Period:** January 2020 - Present (CEG from its February 2022 spin-off from Exelon, TLN from its 2024 relisting, CRWV from its March 2025 IPO, SPCX from its June 2026 IPO, ANT from its November 2026 IPO)
- **Filings:** 320 filings (10-K annual reports, 10-Q quarterly reports, and the 424B4 IPO prospectuses of SpaceX and Anthropic) through December 2026. Anthropic has no periodic report yet, so it has text and tables but no XBRL facts

## ✨ Key Features

### 1. **Structured Financial Data (XBRL)**

- 101,766 reported financial facts (plus 10,601 derived quarterly values) from balance sheets, income statements, cash flow statements, segment and product disclosures and lease, backlog, property and commitment notes
- Every value carries its exact XBRL period (start and end date), classified as a fiscal quarter, fiscal year, year-to-date or balance-sheet date, with fiscal-year/quarter labels that respect non-calendar fiscal years (MSFT: June, ORCL: May, NVDA: late January on a 52/53-week calendar)
- Quarters a filing doesn't report on its own (Q4, and cash-flow quarters, since 10-Qs only report cash flows year-to-date) are derived from year-to-date differences and flagged `is_derived`
- One series per line item even where a company changed the XBRL tag between filings (Meta's `fb_` → `meta_`, Dominion's capex tag), and distinct items that share a label are told apart ("Services (expense)" vs "Services (sales revenue net)", "(basic)" vs "(diluted)")
- **Business segments:** revenue, operating income, capex, D&A and assets per segment, e.g. AWS capex by quarter, or capex for Dominion Energy Virginia (the Data Center Alley utility)
- **Revenue by product, service or customer class:** NVIDIA Data Center (and its Hyperscale / AI Clouds split), Azure, Oracle Cloud Infrastructure, Dominion's high-load (data center) customers and others, under labels of the form "Revenue by product: <name>"
- **Leases:** future payments on leases signed but not yet commenced (the forward data-center pipeline: Microsoft $364.6B, Oracle $288B, Meta $355.7B as of their latest 10-Qs), right-of-use assets obtained for new leases (leased capacity that the cash capex line misses), and CoreWeave's undelivered contracted power in MW
- **Backlog:** remaining performance obligations (contracted revenue not yet recognized), with Google Cloud's share as a segment value
- **Property by class:** gross property and equipment by asset class — servers and network equipment, buildings, construction in progress / assets not yet in service — under labels of the form "Property and equipment, gross: <class>"
- **Purchase commitments** other than leases, as each company totals them (not comparable across companies)
- **Canonical metrics:** `financial_metrics` gives capex, revenue, operating cash flow, D&A and about twenty other line items under one name across companies
- SQL-queryable database for precise numerical queries with date ranges and filtering
- Best for: Revenue, expenses, equity, assets, and specific financial metrics

### 2. **Hybrid Search over Filing Text and Tables**

- 106,603 text chunks (risk factors, MD&A, business descriptions, notes) and 35,591 table chunks. Tables hold figures that are in no XBRL fact the pipeline extracts: Anthropic's contractual obligations, AEP's kWh sales by customer class, Meta's exposure to its data center ventures
- Every chunk carries a context line built from metadata ("NVIDIA (NVDA) quarterly report (10-Q), Q3 fiscal 2027, quarter ended October 25, 2026 | Liquidity"), which is embedded and indexed with it
- Voyage AI embeddings in pgvector (HNSW) and BM25 in plain SQL, merged by reciprocal rank fusion, then reranked by a Voyage cross-encoder
- Best for: Risks, strategies, qualitative discussions, operating statistics, and figures found only in tables

What each step is worth, as the share of 364 test queries (182 passages, each asked as a question and as keywords) whose source passage is in the top 10 for the right company:

| Search | All | Text passages | Tables |
|---|---|---|---|
| Before: `voyage-3-lite` on bare text, no tables | 42% | 77% | 2% |
| + table chunks | 60% | 75% | 44% |
| + context line | 77% | 86% | 66% |
| + `voyage-4-lite` | 86% | 93% | 78% |
| + BM25, fused | 86% | 94% | 78% |
| + `rerank-2.5-lite` (as deployed) | 93% | 96% | 91% |

The last row is the deployed search (`eval --level search`); the others were measured offline while choosing it. BM25 adds nothing measurable on these queries once the other steps are in place. It is kept for exact names and codes: "765-kV" found 3 matching passages in its top 10, and vector search none.

### 3. **Intelligent Query Router**

- Claude classifies each query as quantitative, qualitative, or hybrid, and extracts companies, canonical metrics, line-item keywords, quarterly vs. annual granularity and a date window (as structured output). What it is told about the data (metrics, segments, note disclosures per company) is read from the database on each run
- Text search returns one row per distinct passage (risk-factor language repeated across filings is collapsed, with the span of filings it appears in), respects the question's date window and ranks newer filings first among similar matches
- Automatically retrieves from appropriate data sources, balanced per company
- Synthesizes answers combining numbers with narrative context

## 🏗️ Architecture

```text
┌─────────────────┐
│  User Query     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Query Router   │  ◄── Claude classifies query type
│  (Claude AI)    │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
┌────────┐  ┌────────────┐
│  SQL   │  │  Hybrid    │
│ Query  │  │  Search    │
│ (XBRL) │  │text+tables │
└───┬────┘  └─────┬──────┘
    │             │
    └──────┬──────┘
           │
           ▼
    ┌──────────────┐
    │   Response   │  ◄── Claude synthesizes final answer
    │  Generation  │
    └──────────────┘
```

## 📦 Project Structure

```text
edgar_rag/
├── edgar_rag/                 # the package
│   ├── config.py              # companies (by CIK), dates, models, identity — the one place to edit
│   ├── db.py                  # schema + idempotent migrations
│   ├── sec.py                 # EDGAR access via edgartools
│   ├── facts.py               # XBRL fact extraction, period classification, derived quarters
│   ├── metrics.py             # canonical metrics (capex, revenue, ...) → each company's concepts
│   ├── narrative.py           # section splitting, chunking, context lines
│   ├── tables.py              # filing tables as compact text chunks
│   ├── embeddings.py          # Voyage AI embeddings and reranking
│   ├── ingest.py              # incremental pipeline (update / rebuild-facts / status)
│   ├── query.py               # router, retrieval, synthesis, ask()
│   ├── checks.py              # data-quality checks (python -m edgar_rag check)
│   ├── evals.py               # golden-question scoring (python -m edgar_rag eval)
│   └── __main__.py            # CLI: python -m edgar_rag ...
├── evals/golden.json          # golden questions with known answers
├── evals/retrieval.json       # passages the text and table search should find
├── tests/                     # unit tests (pytest; no network or database)
├── edgar_rag_use_cases.ipynb  # worked analyses: capex, lease pipeline, backlog, depreciation, ...
└── requirements.txt
```

## 🚀 Setup

### Prerequisites

- Python 3.13+
- PostgreSQL 15+ with the pgvector extension (0.8+)
- API Keys:
  - Anthropic API key (for Claude)
  - Voyage AI API key (for embeddings and reranking)

### Installation

1. **Clone the repository:**

   ```bash
   git clone <your-repo-url>
   cd edgar_rag
   ```

2. **Create and activate virtual environment:**

   ```bash
   python -m venv power
   source power/bin/activate  # On Windows: power\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up PostgreSQL:**

   ```sql
   CREATE EXTENSION vector;
   ```

5. **Configure environment variables:**

   Create a `.env` file in the project root:

   ```env
   # Database Configuration
   POSTGRES_USER=your_username
   POSTGRES_PASSWORD=your_password
   POSTGRES_HOST=localhost
   POSTGRES_PORT=5432
   POSTGRES_DB=edgar_rag

   # API Keys
   ANTHROPIC_API_KEY=your_anthropic_key
   VOYAGE_API_KEY=your_voyage_key

   # SEC requires a "Name email" identity for EDGAR access
   SEC_IDENTITY="Your Name you@example.com"

   # Optional overrides
   # CLAUDE_MODEL=claude-sonnet-5-5
   # EMBEDDING_MODEL=voyage-4-lite
   # RERANK_MODEL=rerank-2.5-lite
   ```

### Data Pipeline

One command creates the schema, finds filings that aren't in the database yet, extracts XBRL facts, text and tables, and embeds the new chunks:

```bash
python -m edgar_rag update                 # everything new, all companies
python -m edgar_rag update --tickers SPCX  # one company
python -m edgar_rag update --dry-run       # list what would be ingested
python -m edgar_rag status                 # per-company coverage
```

The pipeline is incremental by accession number, so a refresh after a few months only downloads the new filings. Filings that fail are recorded and retried on the next run. Other commands:

```bash
python -m edgar_rag rebuild-facts   # re-extract XBRL facts for ingested filings (after changing facts.py)
python -m edgar_rag rebuild-series  # recompute series mappings and derived quarters from stored facts (no downloads)
python -m edgar_rag rebuild-chunks  # re-extract and re-embed text and tables (after changing narrative.py or tables.py); --flagged = only filings `check` reports
python -m edgar_rag embed           # embed chunks with no embedding by the configured model
python -m edgar_rag check           # data-quality checks: quarters sum to the year, thin filings, cut-off sections, missing embeddings
python -m edgar_rag eval            # golden questions: --level data (free) | retrieval | answer; --level search = search recall
python -m edgar_rag ask "What was Microsoft's revenue in fiscal Q2 2025?"
```

## 💡 Usage

### Use-Case Notebook

Worked analyses (capex, lease pipeline, backlog, depreciation, segments) plus `ask()` examples:

```bash
jupyter notebook edgar_rag_use_cases.ipynb
```

### Simple Query Interface

```python
# Ask any question about the companies
ask("How much did Amazon spend on infrastructure in 2025?")
ask("What risks does Microsoft mention about AI and power?")
ask("Compare data center spending across the hyperscalers")
```

Or from the shell: `python -m edgar_rag ask "..."`.

### Example Use Cases

**Quantitative Analysis:**

```python
ask("What was Microsoft's total revenue in Q2 2025?")
ask("Compare operating expenses between Meta and Alphabet in 2024")
ask("Show me Amazon's cash flow trends over the past 8 quarters")
ask("How much did Amazon spend on purchases of property and equipment each quarter of 2025?")
ask("What was AWS capex each quarter since 2024?")
ask("How have leases not yet commenced grown at Microsoft, Meta and Oracle over the last two years?")
ask("What were Dominion Energy Virginia's capital expenditures by year?")
```

**Qualitative Analysis:**

```python
ask("What are the main risks Oracle faces in cloud infrastructure?")
ask("How does Meta describe its AI strategy?")
ask("What regulatory concerns are mentioned by these companies?")
ask("How does Dominion Energy describe data center demand growth in its filings?")
ask("What does SpaceX say about Starlink and its capital expenditure plans?")
```

**Hybrid Analysis:**

```python
ask("Analyze Amazon's infrastructure investments and related risk factors")
ask("Compare AI spending and strategic priorities across companies")
ask("What companies mention energy shortages and how much are they investing?")
ask("How is Dominion Energy's generation mix changing alongside hyperscaler capex growth?")
```

## 🔧 Configuration

### Models

Set in `.env` (defaults in `edgar_rag/config.py`):

```env
CLAUDE_MODEL=claude-sonnet-5-5   # query routing + answer synthesis
EMBEDDING_MODEL=voyage-4-lite    # text and table chunks and queries, 512 dimensions
RERANK_MODEL=rerank-2.5-lite     # empty to skip reranking
```

After changing the embedding model, run `python -m edgar_rag embed`: each chunk records the model that embedded it, and those of another model are redone. A different vector size (`EMBEDDING_DIMENSION` in `config.py`) needs `embed --reset`.

### Companies and Date Range

Edit `COMPANIES` and `START_DATE` in `edgar_rag/config.py`. The query router's company list is generated from it, so this is the only place to change:

```python
CompanySpec("SPCX", 1181412, "SpaceX", "Space launch and satellite connectivity",
            ("Space Exploration Technologies", "Starlink"), extra_forms=("424B4",)),
```

Companies are looked up by CIK, not ticker. Tickers get reused: `Company("SPCX")` in edgartools resolves to an unrelated ETF trust, and a new listing may not be in its ticker map at all (ANT). EDGAR's company search gives the CIK. Then run `python -m edgar_rag update`.

## 📊 Database Schema

### `financial_facts`

Structured financial data from XBRL, one row per filing × concept × period × unit:

- `statement_type`: `balance_sheet`, `income_statement`, `cashflow`, `segment`, `leases`, `backlog`, `ppe`, `commitments` or `product_revenue`
- `concept`, `label` (the company's own line-item label), `value`, `unit` (`USD_millions`, `USD_per_share`, `shares`, `pure`, `MW`)
- `segment`: business segment name (e.g. `AWS`); NULL for company totals
- `period_start` / `period_end` / `duration_days`, `fiscal_period` (`Q`, `6M`, `9M`, `FY`, `TTM`, `instant`), `fiscal_year`, `fiscal_quarter`
- `is_derived` for quarters computed from year-to-date differences. The two figures are taken from the same reporting basis: when a later filing recasts a full year but no filing recasts the year-to-date figure (segment reorganizations, discontinued operations), the quarter stays on the originally reported basis rather than mixing the two
- `financial_facts_clean` (view): latest value per company × series × segment × period, so restatements win. `concept` and `label` are the series concept and display label from `fact_series`; the as-filed values are in `reported_concept` / `reported_label`

### `financial_metrics` (view) and `metric_concepts`

The same line item under one name at every company, whatever concept and label each uses: `revenue`, `operating_income`, `capex`, `operating_cash_flow`, `depreciation_amortization`, `construction_in_progress`, `servers_and_network_equipment`, `leases_not_yet_commenced`, `remaining_performance_obligations` and more (the full list, with the concepts each accepts in order of preference, is in `edgar_rag/metrics.py`). `metric_concepts` records which of a company's concepts carries each metric and is recomputed after each ingest. Company totals only.

```sql
SELECT ticker, period_end, value FROM financial_metrics
WHERE metric = 'capex' AND fiscal_period = 'Q' ORDER BY ticker, period_end;
```

The query router picks metrics by name, so a question about capex no longer depends on guessing each company's label.

### `fact_series`

Recomputed per company after each ingest (`facts.build_series`). It maps each reported statement line item (concept + label) to:

- `series_concept`: companies re-tag line items between filings, and the next filing's comparative column then repeats an old period under the new tag. Two concepts are merged when they were used with the same label, never report the same period in one filing, and report the same value for at least one period. The merged series takes the most recent concept.
- `series_label`: the reported label, plus a qualifier taken from the concept name where distinct items in one statement share a label and unit (Oracle's "Services" revenue and expense, basic and diluted EPS).

Segment and lease facts use uniform labels across companies ("Segment capital expenditures", "Leases not yet commenced (future lease payments)") under synthetic `edgar_rag_*` concepts, because companies change the underlying XBRL tags between years. `standard_concept` records the tag each value was read from.

### `document_chunks`

Filing text and tables for search, linked to `filings` by accession:

- `kind`: `text` or `table`. Filter on it when counting passages
- `section`: normalized section name (risk factors, MD&A, business, notes). Sections are found from markdown headings; where those capture less than a fifth of the text, a prospectus-style table of contents or the 10-K/10-Q Item parser is used instead. Page headers converted to headings ("Alphabet Inc." on every page) are ignored
- `context`: company, form, fiscal period and section in one line; `embedding` and `tsv` cover it together with `chunk_text`
- `embedding` (512 dimensions, HNSW index) and `embedding_model`
- `tsv`: full-text index. `chunk_lexemes` and `chunk_corpus` hold the term statistics for BM25, refreshed after each ingest
- A table is one chunk, or several with the header rows repeated. Cells keep the filing's own row and column order rather than being rewritten as "row / column = value", because spanning headers do not always survive the conversion and a value attached to the wrong period would look authoritative. Tables are evidence for answers; they never feed `financial_facts`

### `filings`

One row per filing (keyed by accession), with per-filing ingestion status and counts

### `companies`

Reference table for company information (CIK, sector, fiscal year end), populated from `config.py`

## 🎓 Technical Details

- **Embeddings:** Voyage AI (voyage-4-lite with 512 dimensions); reranking with rerank-2.5-lite
- **Search:** PostgreSQL + pgvector (HNSW) and BM25 in SQL. No BM25 extension: they need superuser rights, and pg_textsearch needs PostgreSQL 17+
- **LLM:** Claude Sonnet 5.5 (Anthropic) for query routing (structured outputs) and response generation
- **Financial Data:** XBRL parsing via edgartools library
- **Database:** PostgreSQL 15+

## 📝 Notes

- SEC requires identity for API access (`SEC_IDENTITY` in `.env`)
- Voyage AI has batch size limit of 128 texts per API call
- The system automatically routes queries based on intent classification
- Financial facts keep the company's own line-item labels; the same concept can be labelled differently across companies (e.g. capex is "Purchases of property and equipment" at Amazon, "Plant construction and other property additions" at Dominion)
- Segment capex exists only where a company tags it: Amazon, Alphabet, Dominion, SpaceX, AEP (its four segments, from 2023), Exelon (each utility) and Talen (PJM / other). Microsoft, Meta, Oracle, NVIDIA, Constellation and Vistra report other segment figures only; CoreWeave reports a single segment
- "Revenue by product" follows each company's own breakdown, which changes over time and can nest (NVIDIA's Hyperscale is part of Data Center), so items need not sum to revenue. Products split over several segments with no company total (some at Vistra and AEP) are left out
- Anthropic has only its IPO prospectus so far: text and tables, no XBRL facts
- AEP's 10-K for 2019 is short as filed: its MD&A and financial statements are in an exhibit, which is not ingested. Its Q1 2020 10-Q has no usable headings, so its text is one unnamed section
- In some filings the reported first three quarters do not add up to the reported nine months (rounding, or entries booked year-to-date only). `check` lists these separately; the derived fourth quarter is the full year minus the nine months
- "Leases not yet commenced" is every company's own tagging, found by a fixed precedence of rules in `facts.py` (dedicated concepts, then lease-labelled purchase obligations). Values are total undiscounted payments over terms of up to 20 years, not annual spending, and some arrangements are conditional. Google's 10-Qs before 2025 and some Oracle 10-Qs don't tag the figure

## 🤝 Contributing

I'm not seeking contributions at this time

## 📄 License

[Your License Here]

## 👤 Author

Daniel Savage (<dan.mcsavage@gmail.com>)

---

**Last Updated:** December 2026
