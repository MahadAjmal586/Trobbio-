"""Documents: read a file (OCR where needed) and keep it in both databases.

Flow for every document (ingest_file):
    file -> text per page (PDF text layer, Word, PowerPoint, Excel, CSV, txt/md)
         -> scanned PDF pages and images go through the OCR (ocr_bridge.py -> ocr/main.py, PP-StructureV3)
         -> pages saved in the document database (store.py, data/documents.db)
         -> pages split into chunks, embedded (nomic-embed-text) and saved in Chroma (chroma_db/)
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

from docx import Document as DocxDocument
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openpyxl import load_workbook
from pptx import Presentation

import ocr_bridge  # OCR (PP-StructureV3) for scanned PDF pages and images
import store  # document database (SQLite): documents + page texts

HERE = Path(__file__).resolve().parent
DOCUMENTS_DIR = HERE / "documents"
CHROMA_DIR = str(HERE / "chroma_db")
COLLECTION = "local_documents"

EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

SUPPORTED = {".pdf", ".txt", ".md", ".docx", ".pptx", ".xlsx", ".csv"} | ocr_bridge.IMAGE_EXTS
SOURCE_LABELS = {"text": "text layer", "ocr": "read by OCR", "text+ocr": "text layer + chart data read by OCR"}

embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_URL)
splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
db = store.connect()
vector_db = Chroma(collection_name=COLLECTION, persist_directory=CHROMA_DIR, embedding_function=embeddings)


# ---------------------------------------------------------------- reading files
def _docx_pages(file: Path) -> list[str]:
    doc = DocxDocument(str(file))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        parts += [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
    return ["\n".join(parts)]


def _pptx_pages(file: Path) -> list[str]:
    slides = []
    for slide in Presentation(str(file)).slides:
        parts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text_frame.text.strip():
                parts.append(shape.text_frame.text)
            if getattr(shape, "has_table", False) and shape.has_table:
                parts += [" | ".join(cell.text.strip() for cell in row.cells) for row in shape.table.rows]
        slides.append("\n".join(parts))
    return slides


def _xlsx_pages(file: Path) -> list[str]:
    sheets = []
    for ws in load_workbook(str(file), read_only=True, data_only=True).worksheets:
        rows = [" | ".join("" if v is None else str(v) for v in row)
                for row in ws.iter_rows(values_only=True) if any(v is not None for v in row)]
        sheets.append(f"Sheet: {ws.title}\n" + "\n".join(rows))
    return sheets


def _csv_pages(file: Path) -> list[str]:
    with open(file, newline="", encoding="utf-8", errors="replace") as f:
        return ["\n".join(" | ".join(row) for row in csv.reader(f))]


def _pages_with_pictures(file: Path) -> list[int]:
    """0-based numbers of the PDF pages that contain pictures."""
    from pypdf import PdfReader

    found = []
    for i, page in enumerate(PdfReader(str(file)).pages):
        try:
            if len(page.images) > 0:
                found.append(i)
        except Exception:  # an unusual image format must not stop the document
            continue
    return found


def _pdf_pages(file: Path):
    pages = [p.page_content for p in PyPDFLoader(str(file)).load()]
    scans = set(ocr_bridge.scanned_pages(file, pages))
    # Pages with pictures (charts, figures, photos) keep their text layer, and the OCR adds the data of any chart
    # on them (a chart is a picture, so the text layer has none of its numbers).
    figures = set(_pages_with_pictures(file)) - scans
    result = [(i + 1, "text", t) for i, t in enumerate(pages)]
    todo = sorted(scans | figures)
    if not todo:
        return result, None
    print(f"   {len(scans)} scanned and {len(figures)} picture page(s) of {len(pages)} -> OCR")
    texts = ocr_bridge.ocr_files([(file, todo)]).get(file, {})
    charts = ocr_bridge.ocr_charts(file, todo)
    for i in scans:
        if texts.get(i):
            result[i] = (i + 1, "ocr", texts[i])
    for i in figures:
        tables = [m for m in (ocr_bridge.chart_markdown(c) for c in charts.get(i, [])) if m]
        if tables:
            result[i] = (i + 1, "text+ocr", pages[i].rstrip() + "\n\n" + "\n\n".join(tables))
    return result, ocr_bridge.LAST_DEVICE


READERS = {".docx": _docx_pages, ".pptx": _pptx_pages, ".xlsx": _xlsx_pages, ".csv": _csv_pages}


def read_pages(file: Path):
    """Text of every page of a file: [(page_no 1-based, source 'text'|'ocr'|'text+ocr', text)] and the OCR device."""
    suffix = file.suffix.lower()
    if suffix in ocr_bridge.IMAGE_EXTS:
        texts = ocr_bridge.ocr_files([(file, None)]).get(file, {})
        return [(i + 1, "ocr", t) for i, t in sorted(texts.items())], ocr_bridge.LAST_DEVICE
    if suffix == ".pdf":
        return _pdf_pages(file)
    if suffix in (".txt", ".md"):
        return [(1, "text", d.page_content) for d in TextLoader(str(file), encoding="utf-8").load()], None
    if suffix in READERS:
        return [(i + 1, "text", t) for i, t in enumerate(READERS[suffix](file))], None
    raise ValueError(f"unsupported file type: {suffix}")


# ---------------------------------------------------------------- both databases
def ingest_file(file: Path, doc_id: int | None = None) -> dict:
    """Read one file (OCR where needed) and save it in both databases. Returns its database row.

    The same content (SHA-256) is stored once: an unchanged file that is already done is skipped."""
    file = Path(file)
    if doc_id is None:
        digest = ocr_bridge.file_hash(file)
        row = store.find_by_hash(db, digest)
        if row is not None and row["status"] == "done":
            print(f"Already indexed: {file.name}")
            return dict(row)
        doc_id = row["id"] if row is not None else store.add_document(db, file.name, digest, str(file), file.stat().st_size)
    store.set_status(db, doc_id, "processing", error=None)
    print(f"Loading: {file}")
    t0 = time.perf_counter()
    try:
        pages, device = read_pages(file)
        pages = [(n, src, t) for n, src, t in pages if t and t.strip()]
        if not pages:
            raise ValueError("no text found in the document (empty, or the OCR could not read it)")
        store.save_pages(db, doc_id, pages)
        chunks = [Document(page_content=c, metadata={"document_id": doc_id, "source": file.name, "page": n - 1,
                                                     "ocr": src != "text"})
                  for n, src, text in pages for c in splitter.split_text(text)]
        vector_db.delete(where={"document_id": doc_id})  # a re-indexed document replaces its old chunks
        vector_db.add_documents(chunks, ids=[f"{doc_id}-{i}" for i in range(len(chunks))])
        store.set_status(db, doc_id, "done", pages=len(pages), ocr_pages=sum(s != "text" for _, s, _ in pages),
                         chunks=len(chunks), ocr_device=device, seconds=round(time.perf_counter() - t0, 1))
        print(f"   {len(pages)} page(s), {len(chunks)} chunk(s) indexed")
    except Exception as e:
        store.set_status(db, doc_id, "failed", error=f"{type(e).__name__}: {e}"[:500],
                         seconds=round(time.perf_counter() - t0, 1))
        print(f"   FAILED: {e}")
    return store.get_document(db, doc_id)


def remove(doc_id: int) -> None:
    """Remove a document from both databases (the file itself stays in documents/)."""
    vector_db.delete(where={"document_id": doc_id})
    store.delete_document(db, doc_id)


def index_folder(rebuild: bool = False) -> None:
    """Index every supported file in documents/ (new or changed ones only, unless rebuild)."""
    global vector_db
    if rebuild:
        print("Rebuilding: both databases are emptied (the OCR cache is kept).")
        vector_db.delete_collection()
        vector_db = Chroma(collection_name=COLLECTION, persist_directory=CHROMA_DIR, embedding_function=embeddings)
        store.reset(db)
    DOCUMENTS_DIR.mkdir(exist_ok=True)
    for file in sorted(DOCUMENTS_DIR.rglob("*")):
        if file.is_file() and file.suffix.lower() in SUPPORTED:
            ingest_file(file)


def search(query: str, k: int):
    """The k chunks that best match the query."""
    return vector_db.similarity_search(query, k=k)
