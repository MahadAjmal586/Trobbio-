"""The document database (SQLite, data/documents.db): what was uploaded, its status, and the text of every page.

Chroma (chroma_db/) holds the searchable chunks; this database holds the full record they come from, so every
answer's source can be traced back to a document and page, and a document can be shown or re-indexed without
running the OCR again.

Tables
  documents  one row per file
      id, filename, sha256 (unique: the same file is stored once), path, size_bytes, uploaded_at,
      status (queued | processing | done | failed), pages, ocr_pages, chunks, ocr_device, seconds, error
  pages      one row per page (slide, sheet) of a document
      document_id, page_no (1-based), text,
      source: "text" = the file's own text layer, "ocr" = read by the OCR (scanned page / image),
              "text+ocr" = text layer plus chart data the OCR read from the pictures on the page
"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "documents.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL UNIQUE,
    path        TEXT NOT NULL,
    size_bytes  INTEGER,
    uploaded_at TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'processing', 'done', 'failed')),
    pages       INTEGER,
    ocr_pages   INTEGER,
    chunks      INTEGER,
    ocr_device  TEXT,
    seconds     REAL,
    error       TEXT
);
CREATE TABLE IF NOT EXISTS pages (
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_no     INTEGER NOT NULL,
    source      TEXT NOT NULL CHECK (source IN ('text', 'ocr', 'text+ocr')),
    text        TEXT NOT NULL,
    PRIMARY KEY (document_id, page_no)
);
"""

_lock = threading.Lock()


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    old = con.execute("SELECT sql FROM sqlite_master WHERE name = 'pages'").fetchone()
    if old and "'text+ocr'" not in old[0]:  # first version: source could only be 'text' or 'ocr'
        with con:
            con.execute("ALTER TABLE pages RENAME TO pages_v1")
            con.executescript(SCHEMA)
            con.execute("INSERT INTO pages SELECT document_id, page_no, source, text FROM pages_v1")
            con.execute("DROP TABLE pages_v1")
    con.executescript(SCHEMA)
    return con


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def find_by_hash(con, sha256: str):
    return con.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()


def add_document(con, filename: str, sha256: str, path: str, size: int) -> int:
    with _lock, con:
        cur = con.execute("INSERT INTO documents (filename, sha256, path, size_bytes, uploaded_at) VALUES (?,?,?,?,?)",
                          (filename, sha256, path, size, now()))
        return cur.lastrowid


def set_status(con, doc_id: int, status: str, **fields) -> None:
    cols = ", ".join(f"{k} = ?" for k in ["status", *fields])
    with _lock, con:
        con.execute(f"UPDATE documents SET {cols} WHERE id = ?", (status, *fields.values(), doc_id))


def save_pages(con, doc_id: int, pages: list[tuple[int, str, str]]) -> None:
    """pages: (page_no 1-based, source 'text'|'ocr', text). Replaces the document's previous pages."""
    with _lock, con:
        con.execute("DELETE FROM pages WHERE document_id = ?", (doc_id,))
        con.executemany("INSERT INTO pages (document_id, page_no, source, text) VALUES (?,?,?,?)",
                        [(doc_id, n, src, t) for n, src, t in pages])


def list_documents(con) -> list[dict]:
    return [dict(r) for r in con.execute("SELECT * FROM documents ORDER BY id DESC")]


def get_document(con, doc_id: int) -> dict | None:
    row = con.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["page_texts"] = [dict(r) for r in con.execute(
        "SELECT page_no, source, text FROM pages WHERE document_id = ? ORDER BY page_no", (doc_id,))]
    return d


def delete_document(con, doc_id: int) -> None:
    with _lock, con:
        con.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


def reset(con) -> None:
    with _lock, con:
        con.execute("DELETE FROM pages")
        con.execute("DELETE FROM documents")
