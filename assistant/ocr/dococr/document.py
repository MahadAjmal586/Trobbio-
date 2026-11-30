"""OCR of one document: every page through PP-StructureV3, then the fixes below, then all output files.

Per page, after PP-StructureV3:
  1. tables are checked against the OCR line geometry and rebuilt when the structure model got them wrong
     (merged rows, columns out of order, a second table swallowed into the first);
  2. 'text' blocks that are really borderless label/value grids (totals, account details) become tables;
  3. text lines the layout model put in no block are inserted where they belong, so they reach the .md and .docx.
Charts are saved as pictures here; add_chart_tables() later turns them into data tables (see dococr/charts.py for
why that is a separate pass on a 4 GB GPU).
"""
from __future__ import annotations

import contextlib
import csv
import json
import logging
import re
import shutil
import time
from dataclasses import dataclass, field
from html import escape, unescape
from pathlib import Path

import numpy as np

from . import tables as T
from .pages import deskew, iter_pages

log = logging.getLogger(__name__)
FIGURE_LABELS = {"image", "chart", "seal", "header_image", "footer_image"}


@dataclass
class Options:
    deskew: bool = True
    pdf_zoom: float = 2.0
    repair_tables: bool = True
    borderless_tables: bool = True
    predict: dict = field(default_factory=dict)  # extra PP-StructureV3 predict() arguments

    @classmethod
    def from_config(cls, cfg: dict) -> "Options":
        return cls(deskew=cfg.get("deskew", True), pdf_zoom=float(cfg.get("pdf_zoom", 2.0)),
                   repair_tables=cfg.get("repair_tables", True), borderless_tables=cfg.get("borderless_tables", True),
                   predict=dict(cfg.get("predict") or {}))


@dataclass
class PageReport:
    tables: list = field(default_factory=list)  # {"rows", "kind": table|borderless|chart, "note"}
    repairs: list = field(default_factory=list)
    figure_text: list = field(default_factory=list)
    unplaced: int = 0


# ------------------------------------------------------------------------------------------------ page fixing
def _new_block(label: str, bbox, content: str):
    from paddlex.inference.pipelines.layout_parsing.layout_objects import LayoutBlock

    return LayoutBlock(label=label, bbox=[int(v) for v in bbox], content=content)


def _bbox(lines: list[T.Line]) -> list[float]:
    return [min(l.x1 for l in lines), min(l.y1 for l in lines), max(l.x2 for l in lines), max(l.y2 for l in lines)]


def _plain(s: str) -> str:
    return re.sub(r"[\s,|]", "", unescape(re.sub(r"<[^>]+>", " ", s or ""))).lower()


def fix_page(res, opts: Options) -> PageReport:
    """Apply the table and lost-text fixes to one PP-StructureV3 page result, in place."""
    rep = PageReport()
    lines = T.ocr_lines(res.get("overall_ocr_res") or {})
    out = []
    for blk in res["parsing_res_list"]:
        out.append(blk)
        inside = [l for l in lines if T.in_box(l, blk.bbox)]
        if blk.label == "table":
            model_rows = T.html_to_rows(blk.content)
            segs = T.split_segments(T.group_rows(inside)) if opts.repair_tables and inside else []
            geo = [T.grid(s) for s in segs]
            reason = None
            if len(geo) > 1:
                reason = f"split into {len(geo)} tables (a second table was inside the first one's box)"
            elif geo:
                reason = T.model_table_is_wrong(model_rows, geo[0])
            if not reason:
                rep.tables.append({"rows": model_rows, "kind": "table", "note": ""})
                continue
            rep.repairs.append(reason)
            blk.content = T.rows_to_html(geo[0])
            rep.tables.append({"rows": geo[0], "kind": "table", "note": f"rebuilt: {reason}"})
            for seg, g in zip(segs[1:], geo[1:]):
                out.append(_new_block("table", _bbox([l for r in seg for l in r]), T.rows_to_html(g)))
                rep.tables.append({"rows": g, "kind": "table", "note": "split off"})
        elif blk.label == "text" and opts.borderless_tables and inside:
            kv = T.kv_table(inside)
            if kv:
                blk.label, blk.content = "table", T.rows_to_html(kv)
                rep.tables.append({"rows": kv, "kind": "borderless", "note": "label/value block"})

    # Text lines in no block: text inside a picture is kept for the .txt; real lost text goes back into the page.
    placed = _plain(" ".join(b.content or "" for b in out))
    figures = [b.bbox for b in out if b.label in FIGURE_LABELS]
    lost = []
    for l in lines:
        key = _plain(l.text.rstrip("-­"))  # blocks re-join hyphenated line ends ("accu-" -> "accurately")
        if len(key) < 2 or key in placed:
            continue
        if any(T.in_box(l, f) for f in figures):
            rep.figure_text.append(l.text)
        else:
            lost.append(l)
    rep.unplaced = len(lost)
    for group in _cluster(lost):
        kv = T.kv_table(group) if opts.borderless_tables else None
        if kv:
            new = _new_block("table", _bbox(group), T.rows_to_html(kv))
            rep.tables.append({"rows": kv, "kind": "borderless", "note": "text the layout model missed"})
        else:
            text = "\n".join(" ".join(l.text for l in r) for r in T.group_rows(group))
            new = _new_block("text", _bbox(group), text)
        pos = next((i for i, b in enumerate(out) if b.bbox[1] > new.bbox[1]), len(out))
        out.insert(pos, new)
    res["parsing_res_list"] = out
    return rep


def _cluster(lines: list[T.Line]) -> list[list[T.Line]]:
    """Group lost lines into blocks: consecutive rows less than two line-heights apart."""
    groups: list[list[T.Line]] = []
    for row in T.group_rows(lines):
        if groups and min(l.y1 for l in row) - max(l.y2 for l in groups[-1]) < 2 * float(np.median([l.h for l in row])):
            groups[-1].extend(row)
        else:
            groups.append(list(row))
    return groups


# ------------------------------------------------------------------------------------------------ the document
def process(pipeline, doc: Path, out_root: Path, opts: Options) -> dict:
    """OCR one document into out_root/<name>/ and return its summary (also written to summary.json)."""
    name = doc.stem
    out = out_root / name
    if out.exists():
        shutil.rmtree(out)
    (out / "pages").mkdir(parents=True)

    t0 = time.perf_counter()
    md_pages, text_parts, tables, charts, blocks = [], [], [], [], {}
    repairs, deskewed, page_errors, unplaced = [], {}, {}, 0
    n_pages = 0
    for i, img in enumerate(iter_pages(doc, opts.pdf_zoom), 1):
        n_pages = i
        if opts.deskew:
            img, angle = deskew(img)
            if angle:
                deskewed[i] = angle
        try:
            res = _predict(pipeline, img, opts.predict)
        except Exception as e:  # one unreadable page must not lose the rest of the document
            msg = _short_error(e)
            log.warning("page %d failed: %s", i, msg)
            page_errors[i] = msg
            md_pages.append({"markdown_texts": f"*[page {i} could not be read: {escape(msg)}]*",
                             "markdown_images": {}, "page_continuation_flags": (True, True)})
            text_parts.append(f"[page {i} could not be read: {msg}]\n\n----- end of page {i} -----\n")
            continue
        rep = fix_page(res, opts)
        res.save_to_json(save_path=str(out / "pages" / f"page{i}.json"))
        _save_layout_images(res, out / "pages", i)
        md, renamed = _page_markdown(res, out, i)
        md_pages.append(md)

        for b in res["parsing_res_list"]:
            blocks[b.label] = blocks.get(b.label, 0) + 1
            content = (b.content or "").strip()
            if b.label == "chart" and b.image is not None:
                image = renamed.get(b.image["path"], b.image["path"])
                charts.append({"page": i, "image": image})
                text_parts.append(f"[chart: {image}]")
            elif b.label == "table":
                text_parts.append("\n".join(" | ".join(r) for r in T.html_to_rows(content)))
            elif content and b.label not in FIGURE_LABELS:
                text_parts.append(content)
        if rep.figure_text:
            text_parts.append("[Text inside figures on this page:]\n" + "\n".join(rep.figure_text))
        text_parts.append(f"\n----- end of page {i} -----\n")

        tables += [{**t, "page": i} for t in rep.tables]
        unplaced += rep.unplaced
        repairs += [f"page {i}: {r}" for r in rep.repairs]
    if n_pages == 0:
        raise ValueError("document has no pages")
    seconds = time.perf_counter() - t0

    md_text = pipeline.concatenate_markdown_pages(md_pages).get("markdown_texts", "")
    (out / f"{name}.md").write_text(md_text, encoding="utf-8")
    write_word(md_text, out, name)
    (out / f"{name}.txt").write_text("\n".join(text_parts), encoding="utf-8")
    _number_tables(tables)
    write_tables(tables, out, name)

    summary = {
        "document": doc.name, "pages": n_pages, "seconds": round(seconds, 2),
        "seconds_per_page": round(seconds / n_pages, 2), "blocks_by_type": blocks,
        "tables": len(tables), "table_shapes": [_shape(t["rows"]) for t in tables],
        "tables_by_kind": {k: sum(t["kind"] == k for t in tables) for k in ("table", "borderless", "chart")},
        "tables_repaired": repairs,
        "charts": charts, "charts_found": len(charts), "charts_read": 0,
        "pages_deskewed": deskewed, "unplaced_text_lines": unplaced, "page_errors": page_errors,
        "output_folder": str(out),
    }
    _save_summary(out, summary, tables)
    return summary


def _predict(pipeline, img: np.ndarray, kwargs: dict):
    """One page through PP-StructureV3, retried once after freeing cached GPU memory if the GPU runs out."""
    for attempt in (1, 2):
        try:
            return next(iter(pipeline.predict(input=img, **kwargs)))
        except Exception as e:
            if attempt == 2 or "memory" not in str(e).lower():
                raise
            free_gpu_cache()


def free_gpu_cache() -> None:
    try:
        import paddle

        paddle.device.cuda.empty_cache()
    except Exception:
        pass


def _short_error(e: Exception) -> str:
    msg = str(e)
    m = re.search(r"(\w+Error: .*?)(?:\n\n|$)", msg.split("Error Message Summary:")[-1].strip(), re.S)
    return f"{type(e).__name__}: " + (m.group(1) if m else msg)[:300].replace("\n", " ")


def _shape(rows) -> str:
    return f"{len(rows)}x{max(map(len, rows), default=0)}"


def _save_layout_images(res, pages_dir: Path, i: int) -> None:
    try:
        for key, image in (res.img or {}).items():
            image.save(pages_dir / f"page{i}_{key}.png")
    except Exception as e:  # the pictures are a nice-to-have
        log.info("layout pictures for page %d skipped: %s", i, e)


def _page_markdown(res, out: Path, i: int) -> tuple[dict, dict]:
    """The page's markdown with its pictures saved under per-page names (box coordinates alone repeat across pages).
    Returns (markdown dict, {old picture path: new path})."""
    md = dict(res.markdown)
    text, images, renamed = md.get("markdown_texts", ""), {}, {}
    for path, image in (md.get("markdown_images") or {}).items():
        new = (Path(path).parent / f"p{i}_{Path(path).name}").as_posix()
        text = text.replace(path, new)
        images[new] = renamed[path] = new
        p = out / new
        p.parent.mkdir(parents=True, exist_ok=True)
        image.save(p)
    md["markdown_texts"], md["markdown_images"] = text, {}
    return md, renamed


def write_word(md_text: str, out: Path, name: str) -> None:
    """<name>.docx from the markdown. PaddleX resolves picture paths against the working directory, so it runs inside
    the document folder (otherwise every picture becomes '[image not exist]')."""
    from paddlex.inference.pipelines.pp_doctranslation.result import MarkdownResult

    try:
        with contextlib.chdir(out):
            MarkdownResult({"markdown_texts": md_text, "input_path": f"{name}.md"}).save_to_word(save_path=".")
    except Exception as e:
        log.warning("Word copy skipped: %s", e)


# ------------------------------------------------------------------------------------------------ chart pass
def add_chart_tables(summary: dict, reader) -> dict:
    """Second pass: read every chart picture of a processed document into a data table and add it after the chart
    in the .md, .docx and .txt, and to tables/ and the .xlsx. Updates and returns the summary."""
    out = Path(summary["output_folder"])
    name = Path(summary["document"]).stem
    md_file, txt_file = out / f"{name}.md", out / f"{name}.txt"
    md, txt = md_file.read_text(encoding="utf-8"), txt_file.read_text(encoding="utf-8")
    tables = json.loads((out / "tables.json").read_text()) if (out / "tables.json").exists() else []
    import cv2

    read = 0
    for c in summary["charts"]:
        img = cv2.imread(str(out / c["image"]))
        rows = reader.read(img) if img is not None else None
        c["read"] = bool(rows)
        if not rows:
            continue
        read += 1
        html = T.rows_to_html(rows).replace("<table>", '<table border="1">')
        md = _insert_after_image(md, c["image"], f'\n\n<div style="text-align: center;">{html}</div>\n')
        txt = txt.replace(f"[chart: {c['image']}]",
                          f"[chart: {c['image']}]\n" + "\n".join(" | ".join(r) for r in rows), 1)
        tables.append({"rows": rows, "kind": "chart", "note": "chart data (PP-Chart2Table)", "page": c["page"]})
    if read:
        tables.sort(key=lambda t: t["page"])  # stable: chart tables follow the page's other tables
        _number_tables(tables)
        md_file.write_text(md, encoding="utf-8")
        txt_file.write_text(txt, encoding="utf-8")
        write_word(md, out, name)
        shutil.rmtree(out / "tables", ignore_errors=True)
        write_tables(tables, out, name)
    summary.update(charts_read=read, tables=len(tables), table_shapes=[_shape(t["rows"]) for t in tables],
                   tables_by_kind={k: sum(t["kind"] == k for t in tables) for k in ("table", "borderless", "chart")})
    _save_summary(out, summary, tables)
    return summary


def _insert_after_image(md: str, image: str, addition: str) -> str:
    i = md.find(image)
    if i < 0:
        return md + addition
    end = md.find("</div>", i)
    end = md.find(">", i) + 1 if end < 0 else end + len("</div>")
    return md[:end] + addition + md[end:]


def _save_summary(out: Path, summary: dict, tables: list[dict]) -> None:
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "tables.json").write_text(json.dumps(tables, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------ table files
def _number_tables(tables: list[dict]) -> None:
    per_page: dict[int, int] = {}
    for t in tables:
        per_page[t["page"]] = per_page.get(t["page"], 0) + 1
        t["index"] = per_page[t["page"]]


def write_tables(tables: list[dict], out: Path, name: str) -> None:
    """Each table as tables/page<p>_table<n>[_kind].csv + .html, and all in <name>_tables.xlsx (numbers as numbers)."""
    if not tables:
        return
    from openpyxl import Workbook
    from openpyxl.styles import Font

    tdir = out / "tables"
    tdir.mkdir(exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    for t in tables:
        stem = f"page{t['page']}_table{t['index']}" + ("" if t["kind"] == "table" else f"_{t['kind']}")
        (tdir / f"{stem}.html").write_text(T.rows_to_html(t["rows"]), encoding="utf-8")
        with open(tdir / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(t["rows"])
        ws = wb.create_sheet(stem[:31])
        for r in t["rows"]:
            ws.append([T.to_number(c) for c in r])
        if t["kind"] != "borderless" and ws.max_row:  # label/value blocks have no header row
            for c in ws[1]:
                c.font = Font(bold=True)
        for col in ws.columns:
            width = max(len(str(c.value or "")) for c in col) + 2
            ws.column_dimensions[col[0].column_letter].width = min(60, max(10, width))
    wb.save(out / f"{name}_tables.xlsx")
