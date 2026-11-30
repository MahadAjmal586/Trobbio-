# Document assistant: OCR + voice + agent

A local, offline assistant for documents. You upload a document on a web page. Scanned pages and images are read
by the OCR (PP-StructureV3), everything is stored in two databases, and a LangGraph orchestrator answers questions
about the documents with a local LLM (Ollama), citing file and page. Questions can be typed or spoken (Whisper), and
the answer can be read aloud by one of the two fine-tuned Urdu voices: **Suno Jano** or **All voices**.

Runs on **shehzada-lab** (RTX A4000 16 GB, WSL2). Nothing leaves the PC: the LLM, the embeddings, the OCR, Whisper and
the voices are local.

## How the parts fit together

```
 browser ──upload──▶ app.py (FastAPI, port 8000) ──queue, one job at a time──▶ documents.py: ingest_file()
                                                                                   │
              PDF with text layer, Word, PowerPoint, Excel, CSV, TXT, MD ─────────┤ read the text directly
              scanned PDF pages, images (png jpg tif webp bmp) ──▶ ocr_bridge.py ─┤
                                       │  runs ocr/main.py (PP-StructureV3) in its own Python (.venv at the repository root)
                                       │  result cached in ocr_cache/ by file content (SHA-256)
                                                                                   ▼
                                  store.py: data/documents.db (SQLite)   ◀── full text of every page
                                  Chroma:   chroma_db/                   ◀── chunks + embeddings (nomic-embed-text)

 browser ──typed or spoken question──▶ app.py ──▶ agent.py: the orchestrator (LangGraph, memory per conversation)

     START ─▶ listen? ─▶ answer ─▶ speak? ─▶ END
              │           │          │
              │           │          └ the chosen voice reads the Urdu answer aloud   ┐
              │           └ top 4 chunks from Chroma ─▶ qwen2.5:7b (Ollama)             ├ voice_server.py (port 8001,
              └ Whisper large-v3-turbo: recording ─▶ text (spoken questions only)      ┘ this PC only) via voice.py
```

| File | What it does |
|---|---|
| `agent.py` | The orchestrator: LangGraph graph `listen → answer → speak` with conversation memory; `ask()` and `ask_voice()`. |
| `documents.py` | Reading files (OCR where needed) and both databases: `ingest_file`, `index_folder`, `search`, `remove`. |
| `voice.py` | Client of the voice service; prepares an answer for reading aloud (drops file names, links, Latin words). |
| `voice_server.py` | The voice service: Whisper + the two Urdu voices, in the TTS training environment (`tts-training/.venv`). |
| `voices/` | The voices: `sunojano/` (checkpoint-34000) and `all30h/` (checkpoint-60000, 25 speakers, `speakers.json`). |
| `chat.py` | Terminal chat (`python chat.py`), same agent and databases. |
| `ocr_bridge.py` | Connects the OCR: decides which pages need it, runs `ocr/main.py` as a separate process, splits its output into pages, caches the result, chooses GPU or CPU. |
| `store.py` | The document database (SQLite). |
| `app.py` | Web server: the routes only (upload, documents, questions typed or spoken, voices, spoken replies). |
| `static/` | The page: `index.html`, `style.css`, `app.js` (no external files, works offline). |
| `audio_cache/` | Spoken replies, deleted after 24 h. Recordings of questions are never kept. |
| `tests/run_integration_tests.py` | End-to-end test, report in `reports/`. |
| `ocr/` | The OCR project itself (unchanged, see `ocr/README.md` and `ocr/DOCUMENTATION.md`). |
| `documents/` | Uploaded files (also: drop files here and run `python chat.py`). |
| `data/documents.db`, `chroma_db/`, `ocr_cache/` | Databases and cache (per PC, not synced). |

## Using it

**Web page:** open `http://shehzada-lab:8000` from any device on the Tailscale network, or `http://localhost:8000`
on the lab PC. Drop files on the page; each one is queued, read and indexed in the background, and its status
changes from *queued* to *processing* to *done* (or *failed*, with the reason). Click a document to see the text of
each page, marked *read by OCR* or *text layer*. Ask questions on the right: type them, or press the microphone,
speak, and press it again. Pick the reply voice above the conversation: *Text only*, *Suno Jano*, or *All voices*
(then also a speaker; the list shows how much training speech each one had). The source chips under an answer open
the page it came from.

Live microphone recording needs a secure page (https or localhost); over `http://shehzada-lab:8000` the browser
blocks it, and the microphone button sends an audio file instead. For live recording from another PC, open a tunnel
and use localhost: `ssh -L 8000:localhost:8000 shehzada-lab`, then `http://localhost:8000`.

**Terminal chat:** stop the web service first (both use the same Chroma files), then
```bash
cd <repository>/assistant
sudo systemctl stop doc-assistant
.venv/bin/python chat.py            # indexes new/changed files in documents/, then chat (exit | new | sources)
.venv/bin/python chat.py rebuild    # empties both databases and indexes documents/ again (OCR results stay cached)
sudo systemctl start doc-assistant
```

**Services** (systemd, start at boot): `ollama` (the LLM server, port 11434), `voice-agent` (Whisper + voices, port
8001, this PC only) and `doc-assistant` (the page, port 8000). If `voice-agent` is down the page still works for typed
questions and says *voice service offline*. Logs: `journalctl -u doc-assistant -f`, `journalctl -u voice-agent -f`.

## What happens to a document

1. **Upload**: saved to `documents/` (never overwriting another file). If a file with the same content (SHA-256)
   is already in the database, it is not stored twice.
2. **Text per page**:
   - PDF: the text layer of each page. A page with fewer than 40 characters of text is a scan, and only those
     pages go to the OCR (a PDF of 100 typed pages with 2 scanned ones OCRs 2 pages).
   - PDF pages with pictures (charts, figures): the text layer is kept and the page also goes to the OCR, which
     reads the data out of any chart (PP-Chart2Table). The chart is added below the page's text as a Markdown
     table with its title, and the page is marked `text+ocr`.
   - Images: OCR.
   - Word (paragraphs + tables), PowerPoint (one page per slide, incl. tables), Excel (one page per sheet),
     CSV, TXT, MD: read directly.
3. **OCR** (`ocr/main.py`, PP-StructureV3): layout, text in reading order, tables as `a | b | c` rows, chart
   data (on the GPU about 4 s per chart, on the CPU about 2 minutes). Settings are in `ocr/config.yaml`; the bridge only overrides the device.
4. **Document database** (SQLite): the document's row and the full text of every page.
5. **Vector database** (Chroma): the pages are split into chunks (1000 characters, 200 overlap), embedded with
   `nomic-embed-text` and stored with `document_id`, file name, page and an `ocr` flag. Re-indexing a document
   replaces its chunks.

## Database structure (data/documents.db)

```sql
documents (
  id INTEGER PRIMARY KEY, filename TEXT, sha256 TEXT UNIQUE, path TEXT, size_bytes INTEGER, uploaded_at TEXT,
  status TEXT  -- queued | processing | done | failed
  pages INTEGER, ocr_pages INTEGER, chunks INTEGER, ocr_device TEXT, seconds REAL, error TEXT
)
pages (
  document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
  page_no INTEGER,           -- 1-based (slide / sheet number for PowerPoint / Excel)
  source TEXT,               -- 'text' (file's own text) | 'ocr' (scan/image) | 'text+ocr' (text + chart data)
  text TEXT,
  PRIMARY KEY (document_id, page_no)
)
```
Chroma collection `local_documents`: one entry per chunk, id `<document_id>-<n>`, metadata
`{document_id, source, page (0-based), ocr}`.

Look inside: `sqlite3 data/documents.db "select id, filename, status, pages, ocr_pages, chunks from documents"`.

## GPU and CPU

The A4000 is shared with the TTS training (`tts-train`), which uses up to 90 % of the card when alone and falls
back to 60 % when other programs use more than 2 GB (see `tts-training/gpu_governor.py`).

- **OCR**: GPU when at least 3500 MB are free at that moment (`OCR_GPU_FREE_MB`), otherwise CPU (much slower,
  about 2 minutes per chart). Force it with `OCR_DEVICE=cpu` or `OCR_DEVICE=gpu:0`. Each OCR run is a separate
  process, so all its GPU memory is returned when it ends.
- **LLM and embeddings** (Ollama): Ollama puts as many layers on the GPU as fit in the free memory, the rest on
  the CPU, and unloads a model after 5 minutes without use.
- **Voice service**: Whisper large-v3-turbo (int8, about 1 GB) and the two voices (about 0.3 GB) stay loaded on the GPU.
- The card is also used by the podcast collectors (`voice-podcast@a/b`, `data-collector/`).
- One job at a time: uploads and questions wait their turn, so two OCR runs never compete for the card.

## API

| | |
|---|---|
| `POST /api/upload` | multipart field `file` → `{id, status, duplicate, filename}` |
| `GET /api/documents` | all documents with status |
| `GET /api/documents/{id}` | one document + `page_texts` |
| `DELETE /api/documents/{id}` | remove from both databases (file stays in `documents/`) |
| `POST /api/ask` | `{"question", "thread_id", "voice"?, "speaker"?}` → reply |
| `POST /api/ask-voice` | multipart `audio` (webm, ogg, wav, mp3, m4a) + `thread_id`, `voice`?, `speaker`? → reply (422 if no speech was heard) |
| `GET /api/voices` | the voices, with the speakers of *All voices* (empty while the voice service is down) |
| `GET /api/audio/{name}` | a spoken reply (wav) |
| `GET /api/status` | queue length, free GPU memory, models, voice service |

reply: `{"answer", "transcript", "language", "sources": [{"document_id", "file", "page", "ocr"}], "audio_url", "voice_error"}`.
`voice` is `sunojano`, `all30h` or empty (text only). A failed spoken reply never fails the answer: `voice_error` says why.

## Testing

```bash
.venv/bin/python tests/run_integration_tests.py --fresh     # the service must be running
```
Uploads 4 documents with known content (digital invoice, digital 2-page report, scanned bank statement as JPG,
the same scan as a PDF without text layer), checks that OCR is used exactly where it should be, that the stored
text contains the known values (account holder, account number, closing balance, largest withdrawal), and asks
the agent 5 questions, including one whose answer is in no document (it must say it could not find it).
Reports: `reports/integration_test_<time>.md` (+ `.json`).

## Limits

- **No login**: anyone on the Tailscale network can open the page. Do not expose port 8000 elsewhere.
- **One writer**: run the web service *or* the terminal chat, not both (Chroma's files).
- **Chunk retrieval only**: questions that need a whole long document (e.g. "summarise the thesis") only see the
  4 best chunks.
- **OCR quality**: see `ocr/CLAUDE.md`: a second small table on a page can come out with the wrong shape, and
  formula recognition is off.
- **Languages**: the OCR is set up for English/Latin script; Urdu documents need a different recognition model.
- **Voices speak Urdu only**: with a voice chosen the agent answers in Urdu script; an English answer is shown
  but not read aloud.
