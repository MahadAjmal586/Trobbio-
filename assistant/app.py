"""Web app for the document assistant: upload documents, read their text, ask by typing or by voice.

    .venv/bin/python app.py            http://<this PC>:8000   (service: doc-assistant; needs voice-agent for voice)

  documents.py     reading + OCR + both databases        agent.py   the orchestrator (listen -> answer -> speak)
  voice.py         client of the voice service           store.py   document database (SQLite)

API
  GET    /                       the page (static/)
  POST   /api/upload             multipart "file"; saved to documents/, queued for OCR + indexing
  GET    /api/documents          every document with its status (queued, processing, done, failed)
  GET    /api/documents/{id}     one document with the text of each page (and whether the OCR read it)
  DELETE /api/documents/{id}     remove it from both databases (the file stays in documents/)
  POST   /api/ask                {"question", "thread_id", "voice"?, "speaker"?} -> reply (below)
  POST   /api/ask-voice          multipart "audio" + form "thread_id", "voice"?, "speaker"? -> reply
  GET    /api/voices             the voices for spoken replies (empty while the voice service is down)
  GET    /api/audio/{name}       a spoken reply (wav, kept 24 h)
  GET    /api/status             queue, GPU memory, models, voice service

  reply: {"answer", "transcript", "language", "sources": [{"file", "page", "ocr"}], "audio_url", "voice_error"}
"""
from __future__ import annotations

import hashlib
import os
import queue
import re
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import agent
import documents
import ocr_bridge
import store
import voice

HERE = Path(__file__).resolve().parent
MAX_UPLOAD_MB = 200
MAX_RECORDING_MB = 25

app = FastAPI(title="Document assistant")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
jobs: "queue.Queue[tuple[int, Path]]" = queue.Queue()
lock = threading.Lock()  # one OCR/index job or question at a time: the GPU and Chroma are shared


def ingest_worker() -> None:
    while True:
        doc_id, path = jobs.get()
        try:
            with lock:
                documents.ingest_file(path, doc_id=doc_id)
        except Exception as e:  # ingest_file records its own errors; this is a last resort
            store.set_status(documents.db, doc_id, "failed", error=str(e)[:500])
        finally:
            jobs.task_done()


def requeue_unfinished() -> None:
    """Documents left queued/processing by a restart are picked up again."""
    for d in store.list_documents(documents.db):
        if d["status"] in ("queued", "processing") and Path(d["path"]).exists():
            jobs.put((d["id"], Path(d["path"])))


def safe_name(name: str | None) -> str:
    name = Path(name or "upload").name
    return re.sub(r"[^\w.\- ()]+", "_", name)[:150] or "upload"


def reply(result: dict) -> dict:
    audio = result.pop("audio", None)
    return {**result, "audio_url": f"/api/audio/{audio}" if audio else None}


def check_voice(voice_id: str | None) -> str | None:
    voice_id = voice_id or None
    if voice_id not in (None, "sunojano", "all30h"):
        raise HTTPException(400, "voice must be sunojano, all30h or empty")
    return voice_id


# ---------------------------------------------------------------- page
@app.get("/")
def page():
    return FileResponse(HERE / "static" / "index.html")


# ---------------------------------------------------------------- documents
@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = safe_name(file.filename)
    if Path(name).suffix.lower() not in documents.SUPPORTED:
        raise HTTPException(400, f"unsupported file type; supported: {', '.join(sorted(documents.SUPPORTED))}")
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_MB} MB")
    documents.DOCUMENTS_DIR.mkdir(exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    dest = documents.DOCUMENTS_DIR / name
    stem, n = dest.stem, 1
    # never overwrite another document with the same name; an identical file already there is reused
    while dest.exists() and ocr_bridge.file_hash(dest) != digest:
        dest = dest.with_name(f"{stem} ({n}){dest.suffix}")
        n += 1
    if not dest.exists():
        dest.write_bytes(data)
    row = store.find_by_hash(documents.db, digest)
    if row is not None and row["status"] in ("done", "queued", "processing"):
        if Path(row["path"]) != dest and dest.exists():
            dest.unlink()  # the same content is already in the database under another file
        return {"id": row["id"], "status": row["status"], "duplicate": True, "filename": row["filename"]}
    doc_id = row["id"] if row is not None else store.add_document(documents.db, dest.name, digest, str(dest), len(data))
    store.set_status(documents.db, doc_id, "queued", error=None)
    jobs.put((doc_id, dest))
    return {"id": doc_id, "status": "queued", "duplicate": False, "filename": dest.name, "queue": jobs.qsize()}


@app.get("/api/documents")
def list_documents():
    return store.list_documents(documents.db)


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: int):
    d = store.get_document(documents.db, doc_id)
    if d is None:
        raise HTTPException(404, "no such document")
    return d


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    if store.get_document(documents.db, doc_id) is None:
        raise HTTPException(404, "no such document")
    with lock:
        documents.remove(doc_id)
    return {"deleted": doc_id}


# ---------------------------------------------------------------- questions
class Question(BaseModel):
    question: str
    thread_id: str = "web"
    voice: str | None = None
    speaker: int | None = None


@app.post("/api/ask")
def ask(q: Question):
    text = q.question.strip()
    if not text:
        raise HTTPException(400, "empty question")
    voice_id = check_voice(q.voice)
    with lock:
        return reply(agent.ask(text, q.thread_id, voice_id, q.speaker))


@app.post("/api/ask-voice")
async def ask_voice(audio: UploadFile = File(...), thread_id: str = Form("web"), voice_id: str = Form("", alias="voice"),
                    speaker: int | None = Form(None)):
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty recording")
    if len(data) > MAX_RECORDING_MB * 1024 * 1024:
        raise HTTPException(413, f"recording larger than {MAX_RECORDING_MB} MB")
    voice_id = check_voice(voice_id)
    try:
        with lock:
            result = agent.ask_voice(data, thread_id, voice_id, speaker)
    except voice.VoiceUnavailable as e:
        raise HTTPException(503, f"speech recognition is not available: {e}")
    except ValueError as e:
        raise HTTPException(400, f"could not read the recording: {e}")
    if not result["transcript"]:
        raise HTTPException(422, "no speech was heard in the recording")
    return reply(result)


# ---------------------------------------------------------------- voice and status
@app.get("/api/voices")
def voices():
    try:
        return voice.voices()
    except (voice.VoiceUnavailable, ValueError):
        return []


@app.get("/api/audio/{name}")
def audio(name: str):
    path = voice.audio_path(name)
    if path is None:
        raise HTTPException(404, "no such audio (replies are kept 24 h)")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/status")
def status():
    return {"queue": jobs.qsize(), "gpu_free_mb": ocr_bridge.gpu_free_mb(), "ocr_gpu_needs_mb": ocr_bridge.OCR_GPU_FREE_MB,
            "llm": agent.LLM_MODEL, "embeddings": documents.EMBEDDING_MODEL, "voice": voice.health()}


if __name__ == "__main__":
    threading.Thread(target=ingest_worker, daemon=True, name="ingest-worker").start()
    requeue_unfinished()
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", 8000)))
