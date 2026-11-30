"""Tables: HTML <-> rows, repairing PP-StructureV3 tables from the OCR line geometry, and borderless key/value blocks.

The table-structure models get two things wrong on our documents:
  * a small borderless block next to a ruled table (invoice totals) is swallowed into the table box and dropped;
  * the header row gets merged with the first data row ("# 1", "Description Dell Latitude ...").
Every text line the OCR read still has an exact box, so both can be repaired by rebuilding the grid from those
boxes: rows from vertical overlap, columns from how many rows have text at each x position.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser

import numpy as np


# ---------------------------------------------------------------------------------------------------- OCR lines
@dataclass(frozen=True)
class Line:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def h(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


def ocr_lines(ocr: dict) -> list[Line]:
    """Text lines from PP-StructureV3's overall_ocr_res (boxes are x1, y1, x2, y2 in page pixels)."""
    return [Line(t.strip(), *map(float, b)) for t, b in zip(ocr.get("rec_texts", []), ocr.get("rec_boxes", []))
            if t and t.strip()]


def in_box(line: Line, box, min_frac: float = 0.5) -> bool:
    """True if at least `min_frac` of the line's area lies inside box (x1, y1, x2, y2)."""
    ix = min(line.x2, box[2]) - max(line.x1, box[0])
    iy = min(line.y2, box[3]) - max(line.y1, box[1])
    return ix > 0 and iy > 0 and ix * iy >= min_frac * (line.x2 - line.x1) * line.h


def group_rows(lines: list[Line]) -> list[list[Line]]:
    """Lines -> rows (top to bottom), each row sorted left to right. Lines share a row when they overlap vertically
    by at least half the smaller line height."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda l: l.cy):
        if rows:
            row = rows[-1]
            top, bot = min(l.y1 for l in row), max(l.y2 for l in row)
            if min(bot, ln.y2) - max(top, ln.y1) >= 0.5 * min(ln.h, float(np.median([l.h for l in row]))):
                row.append(ln)
                continue
        rows.append([ln])
    return [sorted(r, key=lambda l: l.x1) for r in rows]


def column_bands(rows: list[list[Line]], min_rows: int | None = None) -> list[tuple[float, float]]:
    """Column extents: the x ranges where at least `min_rows` rows have text. One wide line (a spanning cell) does
    not bridge two columns because only one row covers the gap."""
    lines = [l for r in rows for l in r]
    if not lines:
        return []
    x0 = int(min(l.x1 for l in lines))
    cover = np.zeros(int(max(l.x2 for l in lines)) - x0 + 2, dtype=np.int32)
    for r in rows:
        hit = np.zeros_like(cover, dtype=bool)
        for l in r:
            hit[int(l.x1) - x0:int(l.x2) - x0 + 1] = True
        cover += hit
    need = min_rows or max(2 if len(rows) > 2 else 1, int(np.ceil(0.2 * len(rows))))
    on = np.concatenate([[False], cover >= need, [False]])
    edges = np.flatnonzero(on[1:] != on[:-1])
    return [(x0 + a, x0 + b - 1) for a, b in zip(edges[::2], edges[1::2])]


def _bands_hit(line: Line, bands) -> list[int]:
    """Indexes of the bands a line overlaps by a meaningful amount."""
    hit = []
    for i, (a, b) in enumerate(bands):
        ov = min(line.x2, b) - max(line.x1, a)
        if ov > 0 and ov >= 0.25 * min(b - a, line.x2 - line.x1):
            hit.append(i)
    if not hit:  # in a gap: nearest band
        cx = (line.x1 + line.x2) / 2
        hit = [min(range(len(bands)), key=lambda i: min(abs(cx - bands[i][0]), abs(cx - bands[i][1])))]
    return hit


def grid(rows: list[list[Line]], bands=None) -> list[list[str]]:
    """Rows of lines -> rows of cell strings, one cell per column band."""
    bands = bands or column_bands(rows)
    out = []
    for r in rows:
        cells = [""] * len(bands)
        for l in r:
            i = _bands_hit(l, bands)[0]
            cells[i] = f"{cells[i]} {l.text}".strip()
        out.append(cells)
    return out


def split_segments(rows: list[list[Line]]) -> list[list[list[Line]]]:
    """Split one detected table region in two where the column structure changes: a run of 2+ rows at the bottom
    that leave the first column empty and fill far fewer columns than the main rows (e.g. invoice totals under the
    line items). Rows that use the first column (section headings like 'Current assets') never trigger a split."""
    if len(rows) < 4:
        return [rows]
    widest = max(map(len, rows))
    bands = column_bands([r for r in rows if len(r) >= 0.6 * widest])  # columns of the main (full) rows only
    if len(bands) < 3:
        return [rows]

    def foreign(r) -> bool:
        used = {i for l in r for i in _bands_hit(l, bands)}
        return 0 not in used and len(r) < 0.6 * len(bands)

    end = len(rows)
    while end > 0 and foreign(rows[end - 1]):
        end -= 1
    if len(rows) - end >= 2 and end >= 2:
        return [rows[:end], rows[end:]]
    return [rows]


def _squash(s: str) -> str:
    return re.sub(r"[\s,|]", "", s).lower()


def model_table_is_wrong(model_rows: list[list[str]], geo_rows: list[list[str]]) -> str | None:
    """Compare the structure model's table with the geometry grid. Returns a reason when the model output is clearly
    wrong, else None (the model is kept: it handles wrapped and spanning cells better than geometry alone)."""
    if not geo_rows or not model_rows:
        return None
    full = [sum(bool(c) for c in r) >= max(2, len(r) - 1) for r in geo_rows]
    geo = [[_squash(c) for c in r] for r in geo_rows]
    merged = {geo[ri][ci] + geo[ri + 1][ci]
              for ri in range(len(geo) - 1) if full[ri] and full[ri + 1]
              for ci in range(min(len(geo[ri]), len(geo[ri + 1]))) if geo[ri][ci] and geo[ri + 1][ci]}
    for r in model_rows:
        cells = [(c, _squash(c)) for c in r if _squash(c)]
        for c, s in cells:
            if s in merged:
                return f"cells from two rows merged into one ('{c[:40]}')"
        # the model row's cells must appear left to right in the geometry row they belong to
        keys = {s for _, s in cells}
        g = max(geo, key=lambda row: len(keys & set(row)))
        if len(keys & set(g)) < 2:
            continue
        pos = -1
        for _, s in cells:
            found = [i for i, x in enumerate(g) if x == s]
            if not found:
                continue
            later = [i for i in found if i > pos]
            if not later:
                return "columns out of order"
            pos = later[0]
    n_full = sum(full)
    if n_full >= 3 and len(model_rows) < 0.75 * n_full:
        return f"{len(model_rows)} rows but {n_full} full text rows on the page"
    return None


# ------------------------------------------------------------------------------------------- borderless key/value
def kv_table(lines: list[Line]) -> list[list[str]] | None:
    """If the lines form a borderless grid (label ... value on every row, values lined up), return its rows.
    Used for blocks the layout model calls 'text' but which are really small tables: totals, account details."""
    rows = group_rows(lines)
    if len(rows) < 2:
        return None
    h = float(np.median([l.h for l in lines]))
    segs_per_row = []
    for r in rows:
        segs = [[r[0]]]
        for l in r[1:]:
            if l.x1 - segs[-1][-1].x2 > 1.5 * h:
                segs.append([l])
            else:
                segs[-1].append(l)
        segs_per_row.append(segs)
    k = len(segs_per_row[0])
    if not 2 <= k <= 4 or any(len(s) != k for s in segs_per_row):
        return None
    for c in range(1, k):  # the value columns must line up (left or right aligned)
        lefts = [s[c][0].x1 for s in segs_per_row]
        rights = [s[c][-1].x2 for s in segs_per_row]
        if min(np.ptp(lefts), np.ptp(rights)) > 2.0 * h:
            return None
    return [[" ".join(l.text for l in seg) for seg in segs] for segs in segs_per_row]


# -------------------------------------------------------------------------------------------------- HTML <-> rows
class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._span = (1, 1)

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            if not self.rows:
                self.rows.append([])
            self._cell = []
            self._span = (_int(a.get("rowspan")), _int(a.get("colspan")))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            self.rows[-1].append((re.sub(r"\s+", " ", "".join(self._cell)).strip(), *self._span))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _int(v) -> int:
    try:
        return max(1, int(str(v).strip('"\'')))
    except (TypeError, ValueError):
        return 1


def html_to_rows(html: str) -> list[list[str]]:
    """Table HTML -> rows of cell text on a regular grid. A cell with colspan/rowspan fills its first slot and leaves
    the slots it covers empty, so every column stays aligned."""
    p = _TableParser()
    p.feed(html)
    grid_: dict[tuple[int, int], str] = {}
    for ri, row in enumerate(p.rows):
        ci = 0
        for text, rs, cs in row:
            while (ri, ci) in grid_:
                ci += 1
            for dr in range(rs):
                for dc in range(cs):
                    grid_[(ri + dr, ci + dc)] = text if dr == dc == 0 else ""
            ci += cs
    if not grid_:
        return []
    n_rows = max(r for r, _ in grid_) + 1
    n_cols = max(c for _, c in grid_) + 1
    return [[grid_.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]


def rows_to_html(rows: list[list[str]]) -> str:
    body = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<html><body><table><tbody>{body}</tbody></table></body></html>"


def pipe_text_to_rows(text: str) -> list[list[str]]:
    """PP-Chart2Table output ('Quarter | Revenue\\nQ1 | 4120') -> rows."""
    return [[c.strip() for c in line.strip().strip("|").split("|")] for line in text.strip().splitlines() if line.strip()]


_NUM = re.compile(r"^\(?-?[\d,]*\d(\.\d+)?\)?$")


def to_number(cell: str):
    """'1,234.50' -> 1234.5 and '(118.6)' -> -118.6 so Excel can add them up; anything else stays text.
    Codes with leading zeros (account numbers, '0412') stay text so the zeros are not lost."""
    s = cell.strip()
    if not _NUM.match(s) or (len(s) > 1 and s.startswith("0") and not s.startswith("0.")):
        return cell
    try:
        v = float(s.strip("()").replace(",", ""))
    except ValueError:
        return cell
    return -v if s.startswith("(") and s.endswith(")") else v
