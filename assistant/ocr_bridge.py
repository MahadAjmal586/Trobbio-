"""Connects the OCR (assistant/ocr, PP-StructureV3) to the document pipeline in documents.py.

documents.py only reads text that is already in a file. Scanned PDF pages and pictures have none, so they go through the
OCR first:
  * images (png, jpg, jpeg, bmp, tif, tiff, webp): every page is OCR'd
  * PDFs: only the pages without a usable text layer (scans) are OCR'd; pages with real text keep it
The OCR returns each page as plain text in reading order, tables as "a | b | c" rows and chart data as tables, so
the chatbot can answer questions about tables and numbers too.

Results are cached in ocr_cache/ by file content (SHA-256), so a document is OCR'd once, however often the vector
database is rebuilt. The OCR runs in its own Python environment (.venv at the repository root, with Paddle) as a separate process:
its packages and the chatbot's packages are not compatible, and Paddle only frees GPU memory when its process ends.

GPU: the card is shared with the TTS training (which falls back to 60 % of the card when other programs need it).
The OCR runs on the GPU when at least OCR_GPU_FREE_MB (3500 MB) is free at that moment, otherwise on the CPU
(user's decision, 25 Nov 2026: "free GPU space or CPU"). Override with OCR_DEVICE=cpu|gpu:0.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OCR_DIR = HERE / "ocr"
CACHE_DIR = HERE / "ocr_cache"
ENV_SH = HERE.parent / "env.sh"  # env.sh at the repository root: activates .venv (Paddle) and the model cache

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MIN_TEXT_CHARS = 40  # a PDF page with less real text than this is treated as a scan
CACHE_VERSION = "2"  # 2: chart tables per page
LAST_DEVICE = None  # device of the latest ocr_files() call ("cached:<device>" when nothing had to run)
PAGE_END = re.compile(r"\n*----- end of page (\d+) -----\n*")


OCR_GPU_FREE_MB = int(os.environ.get("OCR_GPU_FREE_MB", 3500))  # PP-StructureV3 peaked at ~2.5 GB on the thesis
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else "nvidia-smi"


def gpu_free_mb() -> int:
    """Free memory on the card right now (all programs counted), 0 if there is no usable GPU."""
    try:
        out = subprocess.run([NVIDIA_SMI, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) if out else 0
    except Exception:
        return 0


def ocr_device() -> str:
    if os.environ.get("OCR_DEVICE"):
        return os.environ["OCR_DEVICE"]
    return "gpu:0" if gpu_free_mb() >= OCR_GPU_FREE_MB else "cpu"


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scanned_pages(pdf: Path, page_texts: list[str]) -> list[int]:
    """0-based numbers of the PDF pages without a usable text layer."""
    return [i for i, t in enumerate(page_texts) if len("".join(t.split())) < MIN_TEXT_CHARS]


def _cache_file(digest: str, pages: list[int] | None) -> Path:
    key = digest if pages is None else digest + "_p" + hashlib.sha1(",".join(map(str, pages)).encode()).hexdigest()[:12]
    return CACHE_DIR / f"{key}.json"


def chart_markdown(chart: dict) -> str:
    """A chart table from the OCR as a Markdown table, with its title."""
    rows = chart.get("rows") or []
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [list(r) + [""] * (width - len(r)) for r in rows]
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    lines = [f"**Chart: {chart.get('title') or 'untitled'}** (data read from the picture by the OCR)", "",
             "| " + " | ".join(map(cell, rows[0])) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(map(cell, r)) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _charts_by_page(folder: Path, txt: str) -> dict[int, list[dict]]:
    """Chart tables (PP-Chart2Table) per 0-based page of the OCR'd file, with the title printed above each chart."""
    tables = folder / "tables.json"
    if not tables.exists():
        return {}
    titles: dict[int, list[str]] = {}
    for n, page in enumerate(PAGE_END.split(txt)[0::2]):
        lines = page.split("\n")
        titles[n] = [lines[i - 1].strip() if i > 0 else "" for i, l in enumerate(lines) if l.startswith("[chart:")]
    out: dict[int, list[dict]] = {}
    for t in json.loads(tables.read_text(encoding="utf-8")):
        if t.get("kind") != "chart":
            continue
        page = int(t.get("page", 1)) - 1
        k = len(out.get(page, []))
        title = titles.get(page, [])[k] if k < len(titles.get(page, [])) else ""
        out.setdefault(page, []).append({"title": title, "rows": t.get("rows", [])})
    return out


def ocr_charts(path: Path, pages: list[int] | None) -> dict[int, list[dict]]:
    """Chart tables of an already OCR'd file (from the cache): {0-based page: [{title, rows}]}."""
    cache = _cache_file(file_hash(path), pages)
    if not cache.exists():
        return {}
    return {int(k): v for k, v in json.loads(cache.read_text(encoding="utf-8")).get("charts", {}).items()}


def ocr_files(jobs: list[tuple[Path, list[int] | None]]) -> dict[Path, dict[int, str]]:
    """OCR several files in one OCR run (the models load once).

    jobs: (file, pages) with pages = 0-based PDF page numbers to read, or None for every page (images, whole PDFs).
    Returns {file: {0-based page number: text}}; a file the OCR could not read maps to {}.
    """
    global LAST_DEVICE
    results: dict[Path, dict[int, str]] = {}
    todo = []
    for path, pages in jobs:
        digest = file_hash(path)
        cache = _cache_file(digest, pages)
        if cache.exists():
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("version") == CACHE_VERSION:
                results[path] = {int(k): v for k, v in data["pages"].items()}
                LAST_DEVICE = f"cached:{data.get('device')}"
                continue
        todo.append((path, pages, digest, cache))
    if not todo:
        return results

    device = ocr_device()
    LAST_DEVICE = device
    print(f"OCR: {len(todo)} file(s) to read on {device} (cached results are reused) ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="ocr_job_") as tmp:
        tmp = Path(tmp)
        in_dir, out_dir = tmp / "in", tmp / "out"
        in_dir.mkdir()
        page_maps = {}
        for path, pages, digest, _ in todo:
            # file names are the content hash: two documents with the same name cannot collide
            if pages is None:
                shutil.copy(path, in_dir / f"{digest}{path.suffix.lower()}")
                page_maps[digest] = None
            else:
                from pypdf import PdfReader, PdfWriter

                reader, writer = PdfReader(str(path)), PdfWriter()
                for p in pages:
                    writer.add_page(reader.pages[p])
                with open(in_dir / f"{digest}.pdf", "wb") as f:
                    writer.write(f)
                page_maps[digest] = pages

        cfg = yaml.safe_load((OCR_DIR / "config.yaml").read_text()) or {}
        cfg["device"] = device
        charts = cfg.setdefault("charts", {})
        charts["device"] = device
        charts["enabled"] = True  # on the CPU about 2 minutes per chart, acceptable for background jobs
        cfg_file = tmp / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg))

        cmd = (f'set +eu; source "{ENV_SH}"; cd "{OCR_DIR}"; '
               f'exec python main.py --input "{in_dir}" --output "{out_dir}" --config "{cfg_file}"')
        env = dict(os.environ)
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(["bash", "-c", cmd], env=env, text=True)
        if proc.returncode not in (0, 3):  # 3 = some documents failed, the others are fine
            print(f"OCR run failed (exit code {proc.returncode}); scanned pages stay without text.")

        CACHE_DIR.mkdir(exist_ok=True)
        for path, pages, digest, cache in todo:
            txt = out_dir / digest / f"{digest}.txt"
            if not txt.exists():
                print(f"OCR: no result for {path.name}; skipped")
                results[path] = {}
                continue
            raw = txt.read_text(encoding="utf-8")
            parts = PAGE_END.split(raw)
            # parts = [text1, "1", text2, "2", ...]
            by_page = {int(parts[i + 1]) - 1: parts[i].strip() for i in range(0, len(parts) - 1, 2)}
            mapping = page_maps[digest]
            texts = {(mapping[k] if mapping else k): v for k, v in by_page.items() if not mapping or k < len(mapping)}
            charts = {(mapping[k] if mapping else k): v for k, v in _charts_by_page(out_dir / digest, raw).items()
                      if not mapping or k < len(mapping)}
            cache.write_text(json.dumps({"version": CACHE_VERSION, "file": path.name, "device": device,
                                         "pages": texts, "charts": charts}, ensure_ascii=False), encoding="utf-8")
            results[path] = texts
            print(f"OCR: {path.name}: {len(texts)} page(s) read")
    return results
