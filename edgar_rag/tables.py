"""Table extraction for RAG: filing tables as compact, self-describing text chunks.

Narrative chunking drops tables, and most of their figures are in XBRL anyway. Some are not:
a prospectus has no XBRL at all (Anthropic's contractual obligations), and plenty of tables in
10-Ks and 10-Qs are tagged on axes nobody extracts or not at all (AEP's kWh sales by customer
class, Meta's exposure to its data center ventures). Those were invisible to retrieval.

A table becomes one chunk (a long one is split by rows, repeating its header rows):

    The following table summarizes our contractual obligations as of September 30, 2026:
    (in millions) | Payments Due by Year Total | 2026 | 2027 | ...
    Operating leases(1) | $4,224 | $57 | $303 | ...

Cells keep their order under the filing's own header rows. They are deliberately not rewritten
as "row / column = value" records: spanning headers do not survive the conversion to markdown
reliably, and a value attached to the wrong period is worse than a header the reader has to
align. For the same reason table text is evidence for answers, never a source of facts.
"""

import re

MAX_TABLE_CHARS = 1800
MIN_TABLE_CHARS = 80
MAX_CAPTION_CHARS = 300

_SEPARATOR = re.compile(r"^\|[\s:|-]+\|?$")
_NUMBER = re.compile(r"^\(?-?\$?\s*\(?\d[\d,]*(?:\.\d+)?\)?\s*%?$")
_YEAR = re.compile(r"^(?:19|20)\d\d$")
_PREFIX_SYMBOLS = {"$", "€", "£", "¥"}
_SUFFIX_SYMBOLS = {"%", ")", ")%", "x", "¢"}
_DASHES = {"—", "–", "-", "— %", "N/A", "n/a", "NM"}
_JUNK_CAPTION = re.compile(r"^(?:\d{1,3}|F-\d+|[ivxlcdm]+|\(?unaudited\)?|table of contents|"
                           r".{0,120}\(continued\)|\(?in (?:millions|thousands|billions)[^.]{0,60}\)?)$", re.I)
_SKIP_SECTIONS = ("cover page", "signature", "exhibit", "table of contents", "index to", "glossary")


def _clean(cell):
    cell = re.sub(r"<[^>]+>", " ", cell)
    cell = re.sub(r"\s+", " ", cell).strip().strip("*_").strip()
    # The markdown converter reads "(in millions)" as a negative number: "-in millions".
    m = re.match(r"^-\s*(\$?\s*[a-zA-Z].*)$", cell)
    return f"({m.group(1)})" if m else cell


def _rows(block):
    """Cell rows of one markdown table; a line not starting with '|' continues a cell."""
    joined = []
    for line in block:
        if line.startswith("|") or not joined:
            joined.append(line.rstrip())
        else:
            joined[-1] += " " + line.strip()
    rows = [[_clean(c) for c in line.strip().strip("|").split("|")]
            for line in joined if not _SEPARATOR.match(line.strip())]
    rows = [r for r in rows if any(r)]
    width = max((len(r) for r in rows), default=0)
    return [r + [""] * (width - len(r)) for r in rows]


def _is_value(cell):
    return bool(_NUMBER.match(cell)) or cell in _DASHES


def _header_count(rows):
    """Leading rows before the first line item: no label, or only years beside a unit note."""
    for i, row in enumerate(rows):
        values = [c for c in row[1:] if _NUMBER.match(c)]
        if row[0] and values and not all(_YEAR.match(v) for v in values):
            return i
    return 0


def compact(rows):
    """Drop spacer columns and join currency / percent symbols to their number.

    A column that holds no data of its own is folded into the next data column (so a header
    placed over the "$" lands on its value), or into the previous one for "%" and ")".
    """
    if not rows:
        return [], 0
    n_header = _header_count(rows)
    body = rows[n_header:]
    width = len(rows[0])
    content = [{r[j] for r in body if r[j]} for j in range(width)]
    data = [j for j in range(width) if j == 0 or content[j] - _PREFIX_SYMBOLS - _SUFFIX_SYMBOLS]
    target = {}
    for j in range(width):
        after = [d for d in data if d >= j and d > 0]
        before = [d for d in data if d <= j]
        target[j] = before[-1] if (j in data or content[j] & _SUFFIX_SYMBOLS or not after) else after[0]
    out = []
    for row in rows:
        merged = {d: [] for d in data}
        for j, cell in enumerate(row):
            if cell:
                merged[target[j]].append(cell)
        cells = [" ".join(merged[d]) for d in data]
        cells = [re.sub(r"(?<=\d) (?=[%)])", "", re.sub(r"([$€£¥]) (?=[\d(.-])", r"\1", c)) for c in cells]
        out.append(cells)
    return out, n_header


def _is_contents(rows):
    """A table of contents: labels with ascending page numbers."""
    pages = [r[-1] for r in rows if re.fullmatch(r"\d{1,3}", r[-1])]
    return (len(pages) >= 5 and len(pages) >= 0.6 * len(rows) and max(len(r) for r in rows) <= 3
            and [int(p) for p in pages] == sorted(int(p) for p in pages))


def _line(cells):
    return " | ".join(cells).strip(" |")


def table_texts(block, caption=""):
    """Text chunks for one markdown table (a list of lines), or [] if it is not worth indexing."""
    rows, n_header = compact(_rows(block))
    if len(rows) < 2 or _is_contents(rows):
        return []
    lines = [_line(r) for r in rows]
    if sum(len(line) for line in lines) < MIN_TABLE_CHARS:
        return []
    head = ([caption] if caption else []) + lines[:n_header]
    chunks, current = [], []
    room = max(400, MAX_TABLE_CHARS - sum(len(h) + 1 for h in head))
    for line in lines[n_header:]:
        if current and sum(len(c) + 1 for c in current) + len(line) > room:
            chunks.append(current)
            current = []
        current.append(line)
    chunks.append(current)
    return ["\n".join(head + c) for c in chunks]


def _caption(paragraphs):
    """The text introducing a table: the nearest preceding paragraph that says something."""
    for p in reversed(paragraphs[-4:]):
        p = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", p)).strip().lstrip("#").strip(" *_")
        if len(p) < 4 or _JUNK_CAPTION.match(p):
            continue
        if len(p) > MAX_CAPTION_CHARS:  # the end of a paragraph leads into the table
            p = p[-MAX_CAPTION_CHARS:]
            p = p[p.find(" ") + 1:]
        return p
    return ""


def section_tables(content):
    """Table chunks, in order, for the markdown of one section."""
    out, seen, paragraphs, block = [], set(), [], []
    for line in [*content.split("\n"), ""]:
        stripped = line.strip()
        if block and stripped:
            block.append(line)
            continue
        if block:
            for chunk in table_texts(block, _caption(paragraphs)):
                if chunk not in seen:  # repeated page furniture
                    seen.add(chunk)
                    out.append(chunk)
            block, paragraphs = [], []
        if stripped.startswith("|"):
            block = [line]
        elif stripped:
            paragraphs.append(stripped)
    return out


def has_tables(section_name):
    name = section_name.lower()
    return not any(k in name for k in _SKIP_SECTIONS)
