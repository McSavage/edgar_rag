"""Narrative text and table extraction for RAG.

Sectioning and chunking logic is carried over from the original edgar_parser.py.
Chunks record the filing accession, their kind ('text' or 'table', see tables.py) and a
context line naming the company, form, period and section, which is embedded and indexed
together with the text (see chunk_context). `python -m edgar_rag rebuild-chunks` re-extracts
(and re-embeds) filings after a change here.
"""

import re
from collections import Counter
from datetime import date

from . import config, tables
from .facts import fiscal_labels

# Cap per heading-delimited section. It guards against parse noise, but a filing whose whole
# risk-factor section sits under one heading (Meta) runs to ~300 chunks, and at the previous
# cap of 120 the rest was silently dropped.
MAX_CHUNKS_PER_SECTION = 500
# Below this share of the document's non-table text, the heading-based split is assumed to
# have missed the body (few usable headings), and the TOC / Item parsers are tried as well.
MIN_HEADED_COVERAGE = 0.2

SECTION_CANONICAL_MAP = {
    'risks related to our product offerings': 'Risk Factors - Product Offerings',
    'sensitivity analysis': 'Sensitivity Analysis',
    'industry trends and opportunities': 'Industry Trends and Opportunities',
    'commitments and contingencies': 'Commitments and Contingencies',
    'legal proceedings': 'Legal Proceedings',
    'note about forward-looking statements': 'Forward-Looking Statements',
}

SECTION_PATTERN_RULES = [
    ('incorporated herein by reference', 'Incorporation by Reference'),
    ('the information required by this item', 'Incorporation by Reference'),
    ('in addition, our business may be adversely affected if', 'Risk Factors - Additional Risks'),
    ('our international operations expose us to a number of risks', 'Risk Factors - International Operations'),
    ('risks relating to the evolution of our business', 'Risk Factors - Business Evolution'),
    ('operational risks', 'Risk Factors - Operational Risks'),
    ('legal and regulatory risks', 'Risk Factors - Legal and Regulatory'),
    ('strategic and competitive risks', 'Risk Factors - Strategic and Competitive'),
    ('general risks', 'Risk Factors - General'),
    ('critical accounting estimates', 'Critical Accounting Estimates'),
    ('liquidity and capital resources', 'Liquidity and Capital Resources'),
    ('business overview', 'Overview'),
    ('competition among platform-based ecosystems', 'Competition'),
]


def is_narrative_section(section_name):
    """Check if section contains narrative content vs. financial tables."""
    name_lower = section_name.lower()

    exclude_keywords = [
        'balance sheet', 'statement of financial position',
        'income statement', 'statement of operations', 'statement of earnings',
        'cash flow', 'statement of cash flows',
        'stockholders equity', 'shareholders equity', 'statement of equity',
        'statement of comprehensive income',
        'financial statements', 'consolidated statements',
        'table of contents', 'index to', 'index of'
    ]

    if any(kw in name_lower for kw in exclude_keywords):
        return False

    if any(kw in name_lower for kw in ['cover page', 'signatures', 'exhibits', 'header']):
        return False

    return True


def normalize_section_name(section_name):
    """Normalize verbose/sentence-like headings into stable section buckets."""
    if not section_name:
        return 'UNKNOWN'

    raw = re.sub(r'\s+', ' ', section_name.strip())
    lower = raw.lower()

    if lower in SECTION_CANONICAL_MAP:
        return SECTION_CANONICAL_MAP[lower]

    for key, canonical in SECTION_CANONICAL_MAP.items():
        if key in lower:
            return canonical

    for pattern, canonical in SECTION_PATTERN_RULES:
        if pattern in lower:
            return canonical

    if lower.startswith('highlights from the '):
        return 'Highlights'

    if lower.startswith('risks related to '):
        tail = raw[len('Risks Related To '):].strip(' :.-')
        return f"Risk Factors - {tail}" if tail else 'Risk Factors'

    if lower.startswith('note ') and ':' in raw:
        note_title = raw.split(':', 1)[0].strip()
        return note_title

    if len(raw) > 120 or raw.startswith(('•', '-', '*')):
        if 'risk' in lower:
            return 'Risk Factors'
        if 'highlight' in lower:
            return 'Highlights'
        if 'competition' in lower:
            return 'Competition'
        if 'sensitivity' in lower:
            return 'Sensitivity Analysis'
        if 'commitment' in lower or 'contingenc' in lower:
            return 'Commitments and Contingencies'
        return raw[:80].rstrip(' .:;-')

    if raw.isupper() and any(c.isalpha() for c in raw):
        return raw.title()

    return raw


_HEADING = re.compile(r'^#{1,4}\s+(.+)$')
_BARE_DATE = re.compile(r'^[A-Z][a-z]+ \d{1,2}, ?\d{4}$')
_CORPORATE_WORDS = {'inc', 'corp', 'corporation', 'company', 'co', 'platforms', 'com', 'and', 'subsidiaries'}
PAGE_HEADER_REPEATS = 5


def _is_contents_link(heading):
    # "Table of Contents", also as "Table of Content s"
    return re.sub(r'\s', '', heading.strip('# *_').lower()) == 'tableofcontents'


def _is_page_header(heading):
    """The company's own name, a bare date or '... (Continued)': what filings print on every page."""
    text = heading.strip('# *_')
    if _BARE_DATE.match(text) or re.search(r'\(continued\)$', text, re.I):
        return True
    words = re.findall(r'[a-z0-9]+', text.lower())
    return any(words[:len(name)] == name and set(words[len(name):]) <= _CORPORATE_WORDS
               for name in (c.name.lower().split() for c in config.COMPANIES))


def split_into_sections(markdown_text):
    """Split markdown document into sections based on headers."""
    sections = []
    # Page headers converted to headings ("Alphabet Inc.", 26 times in one 10-Q) would take the
    # place of the section the page belongs to, so they are no section break ...
    counts = Counter(m.group(1).strip() for m in map(_HEADING.match, markdown_text.split('\n')) if m)
    # (nor is a "Table of Contents" link repeated as a heading: CoreWeave's 10-Q filed 2025-08-13
    # lost 3/4 of its text to page-sized "Table of Contents" sections, which are not narrative).
    page_headers = {h for h, n in counts.items() if n >= PAGE_HEADER_REPEATS and _is_page_header(h)}
    page_headers |= {h for h in counts if _is_contents_link(h)}
    current_section = {'name': 'HEADER', 'content': []}

    def is_noisy_header(header_text):
        candidate = header_text.strip()
        if not candidate:
            return True
        if candidate.startswith(('•', '-', '*')):
            return True
        if len(candidate) > 180:
            return True
        if sum(ch.isalpha() for ch in candidate) < 3:
            return True
        return False

    for line in markdown_text.split('\n'):
        header_match = _HEADING.match(line)
        if header_match:
            header_text = header_match.group(1).strip()

            # ... unless that section is one that is dropped (a financial statement): the notes
            # that follow on the next page must not be dropped with it.
            page_header = header_text in page_headers
            if (page_header and is_narrative_section(current_section['name'])) or is_noisy_header(header_text):
                current_section['content'].append(line)
                continue

            if current_section['content']:
                sections.append({
                    'name': current_section['name'],
                    'content': '\n'.join(current_section['content'])
                })

            name = 'Notes' if page_header and _is_contents_link(header_text) else header_text
            current_section = {'name': name, 'content': [line]}
        else:
            current_section['content'].append(line)

    if current_section['content']:
        sections.append({
            'name': current_section['name'],
            'content': '\n'.join(current_section['content'])
        })

    return sections


def chunk_text(text, chunk_size=1000, overlap=100):
    """Split text into overlapping chunks for embedding."""
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
    chunks = []
    current_chunk = []
    current_length = 0

    for para in paragraphs:
        para_length = len(para)

        if current_length + para_length > chunk_size and current_chunk:
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = current_chunk[-1:] if overlap > 0 else []
            current_length = len(current_chunk[0]) if current_chunk else 0

        current_chunk.append(para)
        current_length += para_length

    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))

    return chunks


# ── fallback for documents without markdown headings ─────────
# Prospectuses (424B4) are often PDF-style HTML with absolutely positioned text, which
# converts to markdown with no headings and page-sized paragraphs. Their table of
# contents survives as rows like "| RISK FACTORS........ | 27 |", and each section in the
# body starts with "<page> <TITLE>" (or "<page> <Title>"), so sections are recovered from the TOC.
# Some TOCs have no dot leaders ("| RISK FACTORS | 30 |", Anthropic's 424B4). Rows like that
# also occur in ordinary tables, so they are only taken from the first block of consecutive rows.

TOC_ROW = re.compile(r'^\|\s*(?P<title>[^|]*?)\s*\.{3,}[\s…]*\|\s*(?P<page>[ivxlcdm]+|\d{1,3}|F-\d+)\s*\|\s*$')
TOC_ROW_PLAIN = re.compile(r'^\|\s*(?P<title>[^|]*?)\s*\|\s*(?P<page>[ivxlcdm]+|\d{1,3}|F-\d+)\s*\|\s*$')
TOC_MAX_CHUNKS_PER_SECTION = 1000  # sections here are real document sections, not parse noise


def _toc_entries(markdown_text, row, first_block_only):
    entries, toc_end, pos = [], 0, 0
    for line in markdown_text.split('\n'):
        stripped = line.strip()
        m = row.match(stripped)
        title = m['title'].strip() if m else ''
        if m and title.upper() == title and sum(c.isalpha() for c in title) >= 3:
            if title not in {t for t, _ in entries}:
                entries.append((title, m['page']))
                toc_end = pos + len(line)
        elif first_block_only and stripped and not stripped.startswith('|'):  # text, not a table row
            if len(entries) >= 3:
                break
            entries = []  # a stray row or two before the TOC: start over
        pos += len(line) + 1
    return entries, toc_end


def toc_sections(markdown_text):
    entries, toc_end = _toc_entries(markdown_text, TOC_ROW, first_block_only=False)
    if len(entries) < 3:
        entries, toc_end = _toc_entries(markdown_text, TOC_ROW_PLAIN, first_block_only=True)
    if len(entries) < 3:
        return []

    starts, cursor = [], toc_end
    for title, page in entries:
        # The TOC sometimes drops spaces ("RESULTSOF"), so match title characters with optional whitespace.
        title_re = r'\s*'.join(re.escape(c) for c in title if not c.isspace())
        m = (re.compile(rf'(?<![\w.]){re.escape(page)}\s+{title_re}', re.IGNORECASE).search(markdown_text, cursor)
             or _near_page_match(markdown_text, cursor, page, title_re)
             or re.compile(rf'(?<!\w){title_re}(?!\w)').search(markdown_text, cursor)
             or _title_case_match(markdown_text, cursor, title_re))
        if m:
            # Name from the body text (properly spaced), without the leading page number.
            heading = re.sub(r'^(\d{1,3}|[ivxlcdm]+|F-\d+)\s+', '', m.group(), flags=re.IGNORECASE)
            starts.append((m.start(), m.end(), _heading_case(heading)))
            cursor = m.end()
    return [
        {'name': title, 'content': markdown_text[body_start:(starts[i + 1][0] if i + 1 < len(starts) else len(markdown_text))]}
        for i, (_, body_start, title) in enumerate(starts)
    ]


def _near_page_match(markdown_text, cursor, page, title_re):
    """'<page> <Title>' where the printed page is within 3 of the TOC's (Anthropic's 424B4 TOC is
    one page off). The title must start with a capital, so '10 business days' is not 'BUSINESS'."""
    if not page.isdigit():
        return None
    for m in re.finditer(rf'(?<![\w.])(\d{{1,3}})\s+({title_re})', markdown_text[cursor:], re.IGNORECASE):
        if abs(int(m.group(1)) - int(page)) <= 3 and m.group(2)[0].isupper():
            return re.compile(re.escape(m.group())).search(markdown_text, cursor + m.start())
    return None


def _title_case_match(markdown_text, cursor, title_re):
    """Last resort: the title in any case with no page number, starting with a capital
    (short closing sections that share a page, e.g. 'Experts' after 'Legal Matters')."""
    for m in re.finditer(rf'(?<!\w){title_re}(?!\w)', markdown_text[cursor:], re.IGNORECASE):
        if m.group()[0].isupper():
            return re.compile(re.escape(m.group())).search(markdown_text, cursor + m.start())
    return None


_SMALL_WORDS = {'a', 'an', 'and', 'as', 'at', 'by', 'for', 'in', 'of', 'on', 'or', 'the', 'to', 'with'}


def _heading_case(heading):
    words = re.sub(r'\s+', ' ', heading).strip().lower().split(' ')
    titled = [w if (i and w in _SMALL_WORDS) else w[:1].upper() + w[1:] for i, w in enumerate(words)]
    return ' '.join(titled).replace('u.s.', 'U.S.').replace('Non-u.s.', 'Non-U.S.')


def _pieces(text, max_len):
    """Sentence groups of at most ~max_len chars; word-boundary split for run-on text (lists, tables)."""
    current = ''
    for sentence in re.split(r'(?<=[.!?”"])\s+(?=[A-Z“"(])', text):
        while len(sentence) > 2 * max_len:
            cut = sentence.rfind(' ', 0, max_len)
            cut = cut if cut > 0 else max_len
            if current:
                yield current
                current = ''
            yield sentence[:cut]
            sentence = sentence[cut:].lstrip()
        if current and len(current) + len(sentence) + 1 > max_len:
            yield current
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        yield current


def split_long_paragraphs(text, max_len=600):
    """Break page-sized paragraphs into sentence groups so chunk_text can size chunks."""
    out = []
    for para in text.split('\n\n'):
        para = para.strip()
        out.extend([para] if len(para) <= max_len else _pieces(para, max_len))
    return '\n\n'.join(out)


# ── fallback for 10-K/10-Q markdown without headings ─────────
# Some periodic filings (e.g. Dominion's 10-Ks, Oracle 2023-2025) also convert to markdown
# with no headings, and their TOCs don't use dot leaders. edgartools' structured parser
# (filing.obj()) still finds the standard Items, so narrative Items are taken from there.

ITEM_NAMES = {
    "10-K": {"Item 1": "Business", "Item 1A": "Risk Factors", "Item 1C": "Cybersecurity",
             "Item 2": "Properties", "Item 3": "Legal Proceedings",
             "Item 7": "Management’s Discussion and Analysis of Financial Condition and Results of Operations",
             "Item 7A": "Quantitative and Qualitative Disclosures About Market Risk"},
    "10-Q": {"Part I, Item 2": "Management’s Discussion and Analysis of Financial Condition and Results of Operations",
             "Part I, Item 3": "Quantitative and Qualitative Disclosures About Market Risk",
             "Part II, Item 1": "Legal Proceedings", "Part II, Item 1A": "Risk Factors",
             "Part II, Item 5": "Other Information"},
}


def item_sections(filing):
    try:
        doc = filing.obj()
        keys = list(doc.items)
    except Exception as e:
        print(f"      ✗ Item parser failed: {e}")
        return []
    names = ITEM_NAMES.get(filing.form, {})
    sections = []
    for key in keys:
        # Some 10-Qs label items without the "Part I," prefix; those are Part I items.
        lookup = key if key in names or filing.form != "10-Q" or key.startswith("Part") else f"Part I, {key}"
        if lookup not in names:
            continue
        try:
            body = doc[key] or ""
        except Exception:
            continue
        sections.append({"name": names[lookup], "content": _clean_item_text(body)})
    return sections


def _clean_item_text(body):
    """Drop flattened table cells: numeric fragments and short non-heading lines."""
    keep = []
    for para in body.split("\n\n"):
        para = para.strip()
        letters = sum(c.isalpha() for c in para)
        if not para or letters < 0.5 * len(para):
            continue
        if len(para) < 40 and not para.isupper():
            continue
        keep.append(para)
    return "\n\n".join(keep)


_FORM_NAMES = {"10-K": "annual report (10-K)", "10-Q": "quarterly report (10-Q)", "424B4": "IPO prospectus (424B4)"}


_UNNAMED = {"header", "unknown", "full text"}  # placeholders for text outside any named section


def chunk_context(ticker, filing_type, filing_date, period_end, fye_month, section):
    """One line saying where a chunk comes from.

    A passage like "capital expenditures increased 65%" names neither the company nor the
    period, so on its own it embeds close to every other company's. Everything here is known
    metadata, so no model is needed to write it:

        NVIDIA (NVDA) quarterly report (10-Q), Q3 fiscal 2027, quarter ended October 25, 2026 | Liquidity
    """
    spec = config.COMPANIES_BY_TICKER.get(ticker)
    name = f"{spec.name} ({ticker})" if spec else ticker
    form = _FORM_NAMES.get(filing_type, filing_type)
    if period_end and filing_type in config.PERIODIC_FORMS:
        year, quarter = fiscal_labels(period_end, fye_month or 12)
        span = f"{period_end:%B} {period_end.day}, {period_end.year}"
        period = f"fiscal {year}, year ended {span}" if filing_type == "10-K" else f"Q{quarter} fiscal {year}, quarter ended {span}"
    else:
        period = f"filed {filing_date:%B} {filing_date.day}, {filing_date.year}"
    return f"{name} {form}, {period}" + (f" | {section[:120]}" if section and section.lower() not in _UNNAMED else "")


def extract_narrative_chunks(filing, ticker, fye_month=12):
    """Extract text and table chunks from the filing's markdown. Returns (chunks, status)."""
    filing_date, filing_type, accession = filing.filing_date, filing.form, filing.accession_number
    try:
        markdown = filing.markdown()
    except Exception as e:
        print(f"      ✗ Could not get markdown: {e}")
        return [], "failed"

    # Headed markdown (the common case) first. If that yields nothing -- markdown with no
    # usable headings, where everything lands in a 'HEADER' section that is filtered out --
    # recover real sections from a prospectus-style TOC or the 10-K/10-Q Item parser.
    # The fallback also runs when the headings only caught a sliver of the text (Dominion's
    # 2023-24 10-Qs have headings for the short Items but none for MD&A: 5K of 218K characters),
    # and whichever split recovers more text wins.
    headed = table_sections = split_into_sections(markdown)
    pieces = _chunk_sections(headed, MAX_CHUNKS_PER_SECTION, split_paragraphs=False)
    body_chars = sum(len(line) for line in markdown.split('\n') if '|' not in line)
    if _chars(pieces) < MIN_HEADED_COVERAGE * body_chars:
        from_toc = toc_sections(markdown)
        sections = from_toc or (item_sections(filing) if filing_type in ("10-K", "10-Q") else [])
        recovered = _chunk_sections(sections, TOC_MAX_CHUNKS_PER_SECTION, split_paragraphs=True)
        if _chars(recovered) > _chars(pieces):
            pieces = recovered
            # The Item parser returns tables flattened to text, so they still come from the markdown.
            table_sections = from_toc or headed
        if not pieces:
            # No parser found any section (AEP's Q1 2020 10-Q: no headings, no usable TOC). An
            # unnamed section is still searchable; an empty filing is not.
            pieces = _chunk_sections([{'name': 'Full text', 'content': markdown}], TOC_MAX_CHUNKS_PER_SECTION,
                                     split_paragraphs=True)

    period_end = getattr(filing, "period_of_report", None) if filing_type in config.PERIODIC_FORMS else None
    period_end = date.fromisoformat(str(period_end)[:10]) if period_end else None
    filed = date.fromisoformat(str(filing_date)[:10])
    return [{
        'accession': accession,
        'ticker': ticker,
        'filing_date': filing_date,
        'filing_type': filing_type,
        'kind': kind,
        'section': section_name,
        'chunk_index': i,
        'context': chunk_context(ticker, filing_type, filed, period_end, fye_month, section_name),
        'chunk_text': chunk,
    } for kind, found in (('text', pieces), ('table', table_pieces(table_sections)))
      for section_name, i, chunk in found], "ok"


def table_pieces(sections):
    """[(section_name, chunk_index, chunk_text)] for the tables of every section.

    Unlike text, tables are also taken from the financial statements and their notes: that is
    where most of them are.
    """
    out, next_index, seen = [], {}, set()
    for section in sections:
        if not tables.has_tables(section['name']):
            continue
        name = normalize_section_name(section['name'])
        for chunk in tables.section_tables(section['content']):
            if chunk in seen:
                continue
            seen.add(chunk)
            i = next_index.get(name, 0)
            next_index[name] = i + 1
            out.append((name, i, chunk))
    return out


def _chars(pieces):
    return sum(len(chunk) for _, _, chunk in pieces)


def _chunk_sections(sections, max_chunks, split_paragraphs):
    """[(section_name, chunk_index, chunk_text)] for the narrative sections."""
    out = []
    next_index = {}  # sections can repeat a name (e.g. "Revenue" under quarter and YTD discussions)
    for section in sections:
        section_name = normalize_section_name(section['name'])
        section_content = section['content']

        if not is_narrative_section(section_name):
            continue

        if len(section_content) < 200:
            continue

        lines = section_content.split('\n')
        narrative_lines = []
        in_table = False

        for line in lines:
            if '|' in line:
                in_table = True
            elif in_table:
                in_table = False
                narrative_lines.append('')

            if not in_table:
                narrative_lines.append(line)

        narrative = '\n'.join(narrative_lines).strip()

        if len(narrative) < 200:
            continue

        if split_paragraphs:
            narrative = split_long_paragraphs(narrative)
        chunks = chunk_text(narrative)
        if len(chunks) > max_chunks:
            chunks = chunks[:max_chunks]

        # Continue numbering across same-named sections; restarting at 0 used to collide on
        # the (accession, section, chunk_index) key and silently drop the later section.
        start = next_index.get(section_name, 0)
        out.extend((section_name, start + i, chunk) for i, chunk in enumerate(chunks))
        next_index[section_name] = start + len(chunks)
    return out


CHUNK_COLUMNS = ["accession", "ticker", "filing_date", "filing_type", "kind", "section", "chunk_index", "context",
                 "chunk_text"]
