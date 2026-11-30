# Document OCR — full documentation

Turns PDFs and scanned images (invoices, bank statements, financial reports, theses) into editable, structured
output: Markdown, plain text, Word, Excel tables and chart data. Everything runs locally on the GPU; no document
ever leaves the machine.

- **Engine:** PaddleOCR 3.7.0 / PaddleX 3.7.2, pipeline **PP-StructureV3**, on **PaddlePaddle-GPU 3.0.0** (CUDA 11.8).
- **Charts:** PP-Chart2Table (a GOT-OCR vision-language model), run as a second pass.
- **Our own code** (`dococr/`): page loading and deskew, table repair, borderless-table detection, recovery of lost
  text lines, chart-to-table, and all output files.

Contents

1. [Quick start (lab PC)](#1-quick-start-lab-pc)
2. [What you get out](#2-what-you-get-out)
3. [How it works](#3-how-it-works)
4. [The fixes on top of PP-StructureV3](#4-the-fixes-on-top-of-pp-structurev3)
5. [Charts](#5-charts)
6. [Configuration (`config.yaml`)](#6-configuration-configyaml)
7. [Code map](#7-code-map)
8. [Models](#8-models)
9. [Tests and results](#9-tests-and-results)
10. [Environment and GPU sharing](#10-environment-and-gpu-sharing)
11. [Troubleshooting](#11-troubleshooting)
12. [Known limitations](#12-known-limitations)

---

## 1. Quick start (lab PC)

```bash
cd <repository>/assistant/ocr
cp /path/to/*.pdf input/          # PDF, PNG, JPG, JPEG, BMP, TIF, TIFF, WEBP
./run_lab.sh                      # every file in input/
./run_lab.sh --only invoice.pdf   # just one file
./run_lab.sh --input input_tests --output output_tests   # the 3 test documents
```

`run_lab.sh` loads the shared environment (`<repository>/env.sh`) and runs `main.py`. On the laptop the same thing is
`./run_ocr.sh` (it adds bumblebee's `optirun` for the RTX 2050 and keeps the laptop awake).

Command-line options of `main.py`:

| Option | Meaning |
|---|---|
| `--only a.pdf b.jpg` | process only these file names from the input folder |
| `--input DIR` | input folder (default `input_dir` in config.yaml → `input/`) |
| `--output DIR` | output folder (default `output_dir` → `output/`) |
| `--config FILE` | another settings file (or set `$OCR_CONFIG`) |

Exit codes: `0` all documents fine, `1` no documents found, `2` GPU requested but not visible, `3` at least one
document failed (the others are still written).

## 2. What you get out

For each document `X.pdf`, a folder `output/X/`:

| File | Contents |
|---|---|
| `X.md` | the whole document as Markdown: headings, paragraphs, tables (HTML), pictures, chart data tables |
| `X.txt` | plain text in reading order, tables as `a \| b \| c`, text found inside figures, page separators |
| `X.docx` | the Markdown as a Word document, pictures embedded |
| `X_tables.xlsx` | every table on its own sheet; numbers are real numbers (`1,234.50` → 1234.5, `(118.6)` → -118.6) |
| `tables/` | each table as `.csv` and `.html`: `page1_table2`, `..._borderless` (label/value block), `..._chart` |
| `tables.json` | all tables with page, kind and repair note |
| `pages/` | PP-StructureV3's raw result per page (`pageN.json`) and layout pictures (`pageN_*.png`) |
| `imgs/` | pictures and charts cut out of the pages (`p{page}_img_in_..._box_...jpg`) |
| `summary.json` | pages, time, blocks by type, table shapes, repairs, charts found/read, deskew angles, unplaced lines, page errors |

For the whole run: `output/run_report.md` (+ `.json`) — one row per document with pages, time, tables
(ruled / borderless / chart), repairs, charts read, unplaced lines, status, peak GPU memory, and notes for every
repaired table, straightened page and failed page.

Number conversion keeps codes as text: account numbers and anything with a leading zero (`0412`), percentages
(`32.5%`) and ids (`INV-2026`) are not turned into numbers.

## 3. How it works

```
input/ ──► main.py
            │
            ├─ Phase 1  (worker process 1)  PP-StructureV3 on every document
            │    for each page:
            │      pages.iter_pages   render PDF at 144 dpi / read image (BGR)
            │      pages.deskew       straighten 0.3–5° tilts (scans)
            │      PP-StructureV3     orientation → layout → OCR → tables → reading order
            │      document.fix_page  repair tables, borderless tables, lost text lines
            │      → pages/*.json, imgs/, Markdown per page
            │    → X.md, X.txt, X.docx, X_tables.xlsx, tables/, summary.json
            │    (process exits → all its GPU memory is returned)
            │
            ├─ Phase 2  (worker process 2, only if charts were found)
            │      PP-Chart2Table on each chart image → data table
            │      → inserted after the chart in .md/.docx/.txt, plus tables/ and .xlsx
            │
            └─ report.write_run_report → output/run_report.md
```

Why two processes: Paddle keeps a model's GPU memory until the process ends (`pipeline.close()` does not free it).
On the 4 GB laptop card the OCR models (~1.2 GB) and the chart model (~2.6 GB working) cannot be loaded together,
so each phase runs in its own spawned process. On the lab PC's 16 GB A4000 this is not needed for memory, but it is
kept so the code is identical on both machines and other jobs on the card get the memory back between phases.

A failure is contained at every level: a page that cannot be read becomes a note in the output and the rest of the
document continues; a document that fails is reported and the next one runs; if the chart pass fails the charts stay
as pictures and everything else is already written. A GPU out-of-memory error is retried once after freeing the
cache.

### PP-StructureV3 stages used

| Stage | Model | On? |
|---|---|---|
| page orientation (90/180/270°) | PP-LCNet_x1_0_doc_ori | yes |
| unwarping (photos of curved pages) | UVDoc | no (slow; only for photos) |
| layout detection | PP-DocLayout_plus-L | yes |
| region detection | PP-DocBlockLayout | yes |
| text detection | PP-OCRv5_mobile_det | yes |
| text recognition | PP-OCRv5_server_rec | yes |
| text-line orientation | PP-LCNet_x1_0_textline_ori | no |
| table classification (ruled / borderless) | PP-LCNet_x1_0_table_cls | yes |
| table structure | SLANeXt_wired, SLANet_plus | yes |
| table cell detection | RT-DETR-L_wired / wireless_table_cell_det | yes |
| formula → LaTeX | PP-FormulaNet | no (see §12) |
| seals / stamps | PP-OCRv4 seal | no |
| charts | PP-Chart2Table | yes, as phase 2 (§5) |

## 4. The fixes on top of PP-StructureV3

All in `dococr/`, applied per page in `document.fix_page()`. Each one is switchable in `config.yaml`.

### 4.1 Deskew (`pages.py`, `deskew: true`)

PP-StructureV3 only corrects 90° turns. A scan tilted by 1–2° puts the right end of a row higher than the left,
which scrambles label/value pairs and table columns. `estimate_skew` binarises the page (Otsu), then finds the
rotation with the sharpest horizontal projection profile: coarse search in 0.5° steps over ±5°, then 0.05° steps.
Pages are rotated only above 0.3° (digital PDFs measure 0 and are untouched), with linear interpolation and the
paper colour as the border. Linear rather than cubic: on the blurred test scan cubic/Lanczos turned "III" into "IIl".

### 4.2 Table repair (`tables.py`, `repair_tables: true`)

The table-structure models fail in two ways on our documents:

1. a small borderless block next to a ruled table (invoice totals) is swallowed into the table's box and dropped;
2. the header row is merged into the first data row (`"# 1"`, `"Description Dell Latitude ..."`).

But every OCR line still has an exact box, so the grid can be rebuilt from geometry:

- **Rows** (`group_rows`): lines that overlap vertically by at least half the smaller line height.
- **Columns** (`column_bands`): for each x position, count how many rows have text there; a column is a run of x
  where at least ~20% of the rows (min 2) have text. One wide spanning cell cannot bridge two columns, because only
  one row covers the gap.
- **Split** (`split_segments`): columns are measured on the full rows only (≥60% of the widest row). A run of ≥2
  rows at the bottom that leaves the first column empty and fills under 60% of the columns is a second table
  (e.g. Subtotal / Discount / Tax / Total) and is split off into its own table. Rows that use the first column
  (section headings like "Current assets") never cause a split.
- **Is the model wrong?** (`model_table_is_wrong`) The model's table is kept unless it is clearly wrong, because it
  handles wrapped and spanning cells better than geometry alone. It is replaced when:
  - a model cell equals two vertically adjacent geometry cells joined (rows merged);
  - a model row's cells appear in a different left-to-right order than in the matching geometry row (each model row
    is matched to its best-overlapping geometry row; duplicate values are walked left to right);
  - the model has fewer than 75% as many rows as there are full text rows.

Every repair is recorded (`summary.json` → `tables_repaired`, the run report's Notes, and the table's note).

### 4.3 Borderless tables (`kv_table`, `borderless_tables: true`)

Blocks the layout model calls *text* but that are really tables (totals, account details, "Total Debits ...
146,285.01"). Lines are grouped into rows; each row is cut into segments at gaps wider than 1.5 line heights. It is a
table when every row has the same number of segments (2–4) and each value column lines up (left or right edges
within 2 line heights). Paragraphs and ragged label/value text are left alone.

### 4.4 Lost text lines

The layout model sometimes puts an OCR line into no block, so it would be missing from the `.md`/`.docx`. After
the fixes, every OCR line is checked against the text of all blocks (spaces ignored, line-end hyphens removed so
"accu-" matches "accurately"):

- text inside a picture/chart → only listed in the `.txt` under "Text inside figures";
- anything else is really lost → grouped into blocks (rows less than two line heights apart), turned into a table
  if it is a label/value grid, otherwise a text block, and inserted at its vertical position.

The count is `unplaced_text_lines` in the summary (thesis: 343 → 9 after these fixes).

## 5. Charts

`charts.py` + `compat.py`, settings under `charts:`.

PP-StructureV3's own `use_chart_recognition` does not work on a 4 GB card: PaddleX ships PP-Chart2Table as float32
safetensors (2.2 GB) and loads them on the GPU before casting, peaking above 3.7 GB. So:

1. `prepare_model()` converts the official model once to a **float16 copy** (`PP-Chart2Table_fp16`, 1.1 GB) next to
   the original in the model cache.
2. In phase 2 `ChartReader` loads it and reads each chart crop (`imgs/p{page}_img_in_chart_box_*.jpg`) → pipe text
   (`Quarter | Revenue`) → rows. About 2–4 s per chart on the GPU, ~2 min on the CPU.
3. `add_chart_tables` inserts the data table right after the chart picture in `.md`, `.docx` and `.txt`, adds it to
   `tables/` (`..._chart.csv`) and the `.xlsx`, and updates `charts_read` in the summary.

`compat.patch_paddlex()`: PaddleX imports all its document-VLM model code at once; PaddleOCR-VL needs fused GPU ops
that exist only from Paddle 3.1 (`fused_rms_norm_ext`, ...), which breaks the import of PP-Chart2Table too. On
Paddle 3.0 the PaddleOCR-VL module is replaced by a stub (it is never used). On Paddle ≥ 3.1 the patch does nothing.
**Paddle stays at 3.0.0 on purpose** — do not upgrade it.

## 6. Configuration (`config.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `device` | `gpu:0` | `cpu` to run without a GPU |
| `input_dir` / `output_dir` | `input` / `output` | relative to the ocr folder |
| `pdf_zoom` | `2.0` | PDF render scale (2 × 72 = 144 dpi); 3.0 helps tiny print, costs time/memory |
| `deskew` | `true` | §4.1 |
| `repair_tables` | `true` | §4.2 |
| `borderless_tables` | `true` | §4.3 |
| `charts.enabled` / `charts.device` | `true` / `gpu:0` | §5 |
| `charts.model_dir` | (auto) | use an existing PP-Chart2Table directory |
| `pipeline.*` | | PP-StructureV3 switches: `use_doc_orientation_classify`, `use_doc_unwarping`, `use_textline_orientation`, `use_table_recognition`, `use_formula_recognition`, `use_seal_recognition`, `use_region_detection` |
| `models.*` | mobile det, server rec, batch 4 | any PP-StructureV3 model argument |
| `predict` | `{}` | extra `predict()` arguments, e.g. `use_table_orientation_classify: false` |

On the lab PC's 16 GB card you can use the more accurate server detector and a bigger batch:

```yaml
models:
  text_detection_model_name: PP-OCRv5_server_det
  text_recognition_model_name: PP-OCRv5_server_rec
  text_recognition_batch_size: 16
```

and turn on formulas for documents that need them (`use_formula_recognition: true`). Keep a separate config file for
that (`./run_lab.sh --config config_lab.yaml`) so the laptop's settings stay as they are.

## 7. Code map

```
ocr/
├── main.py            command line, the two worker phases, run report
├── config.yaml        settings (§6)
├── run_ocr.sh         laptop launcher (optirun, keeps the laptop awake)
├── run_lab.sh         lab PC launcher (sources ../env.sh)
├── requirements.txt   pinned packages (paddlepaddle-gpu is installed separately, see §10)
├── requirements-dev.txt  test tools (rapidfuzz, reportlab, matplotlib)
├── dococr/
│   ├── pages.py       iter_pages (PDF via pypdfium2, multi-page TIFF, images), estimate_skew, deskew
│   ├── tables.py      Line, group_rows, column_bands, grid, split_segments, model_table_is_wrong, kv_table,
│   │                  html_to_rows (rowspan/colspan), rows_to_html, pipe_text_to_rows, to_number
│   ├── document.py    Options, fix_page, process (one document → all files), write_word, add_chart_tables,
│   │                  write_tables (.csv/.html/.xlsx), summaries
│   ├── charts.py      prepare_model (fp16 copy), ChartReader
│   ├── compat.py      patch_paddlex (Paddle 3.0 + PaddleX 3.7 chart import fix)
│   └── report.py      write_run_report, gpu_peak_mb
├── input/             your documents
├── input_tests/       the 3 test documents
├── output/            results (latest laptop run included for reference)
└── tests/
    ├── test_postprocess.py   15 unit tests, no GPU needed
    ├── make_test_docs.py     builds the 3 test documents + ground truth
    ├── evaluate.py           scores output/ against tests/ground_truth → output/test_report.md
    ├── data/                 the test documents
    └── ground_truth/         exact expected values
```

## 8. Models

Downloaded automatically on first run into `$PADDLE_PDX_CACHE_HOME/official_models`
(`<repository>/models/paddlex/official_models` on the lab PC, shared with every project), about 4.3 GB in total:
PP-DocLayout_plus-L, PP-DocBlockLayout, PP-LCNet_x1_0_doc_ori / table_cls / textline_ori, PP-OCRv5_mobile_det,
PP-OCRv5_server_det, PP-OCRv5_server_rec, SLANeXt_wired, SLANet_plus, RT-DETR-L_wired/wireless_table_cell_det,
PP-Chart2Table_safetensors (2.2 GB) and the generated PP-Chart2Table_fp16 (1.1 GB).

After the first run no network access is needed (`PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`).

## 9. Tests and results

```bash
cd <repository>/assistant/ocr && source ../env.sh
python -m unittest discover -s tests -v                       # 15 unit tests, ~2 s, no GPU
./run_lab.sh --input input_tests && python tests/evaluate.py  # full test set → output/test_report.md
```

Unit tests use the real OCR line boxes of the test invoice: totals split off, merged header detected, a good model
table kept, reversed columns detected, section headings not split, borderless blocks, paragraphs not taken for
tables, rowspan/colspan, HTML escaping, chart text, number conversion, deskew angle accuracy (±0.15°), straight and
blank pages untouched.

Latest results (laptop, RTX 2050, 23 Nov 2026):

| Document | Result |
|---|---|
| invoice (digital PDF) | 7/7 key fields, 35/35 numbers, both tables 100% exact with correct shape, 3.6 s |
| bank statement (scan: 1.3° skew, noise, blur, JPEG q55) | 4/5 key fields, 45/45 numbers, both tables 100%, 4.1 s |
| quarterly report (2 pages, chart, 2 tables) | 3/3 key fields, 48/48 numbers, tables 100%, chart 5/5 values, text 99.8 |
| thesis, 117 pages | 204.6 s (1.75 s/page), peak GPU 1433 MB, 9 unplaced lines, chart 1/1, Word file with all 167 images |

Before these fixes: 3/6 test tables right, thesis 255 s / 2551 MB / 343 unplaced lines, charts off.

## 10. Environment and GPU sharing

The lab PC (`shehzada-lab`, folder `<repository>`, Windows + WSL2 Ubuntu 26.04, RTX A4000 16 GB, i9-14900, 31 GB RAM) has one shared
environment for every project in `<repository>`:

| Path | What |
|---|---|
| `<repository>/env.sh` | `source` it in every shell/script |
| `<repository>/.venv` | Python 3.11 venv (Paddle 3.0.0 does not support the system Python 3.14) |
| `<repository>/.python` | the uv-managed Python 3.11 itself |
| `<repository>/.tools` | `uv` (fast installer) |
| `<repository>/models/` | shared model cache: `paddlex/`, `huggingface/`, `torch/` |
| `<repository>/setup/` | requirement files and install logs |

Install (already done; to rebuild from scratch):

```bash
cd <repository> && source env.sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python paddlepaddle-gpu==3.0.0 \
    --index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/ \
    --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
uv pip install --python .venv/bin/python -r setup/ocr-requirements.txt
```

The cu118 build runs on the newer Windows driver (CUDA 12.8) because the CUDA 11.8 runtime and cuDNN come from pip
(`nvidia-*-cu11`) and `env.sh` puts them, plus WSL's `/usr/lib/wsl/lib/libcuda.so`, on `LD_LIBRARY_PATH`.

How the GPU is shared between jobs (`env.sh`):

- `FLAGS_allocator_strategy=auto_growth` — Paddle takes memory as it needs it instead of reserving most of the card;
- PyTorch jobs cap themselves (voice collector: `gpu_memory_limit_gb`); `expandable_segments` is not used because WSL2 does not support it;
- `OMP_NUM_THREADS=8` — one job does not take all 32 CPU threads;
- the OCR's two phases run in separate processes, so its memory is returned to the card between phases and at the end.

Check the card at any time with `gpu` (defined by `env.sh`) or `nvidia-smi`. Note the card is also used from the
Windows side; Windows jobs show memory use in `nvidia-smi` but no process name inside WSL.

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `GPU requested but Paddle cannot see it` | run through `run_lab.sh` (it sources `env.sh`); check `nvidia-smi` works; or `device: cpu` |
| `libcuda.so` / `libcudnn` not found | `env.sh` not sourced, or the venv lacks the `nvidia-*-cu11` packages |
| out of memory | another job is using the card (`gpu`); the page is retried once automatically; else use mobile models or lower `pdf_zoom` |
| chart pass fails | the charts stay as pictures; check the message in the console; model dir under `models/paddlex/official_models/PP-Chart2Table_fp16` |
| `fused_rms_norm_ext` / PaddleOCR-VL import error | `patch_paddlex()` not called — only happens if chart code is used outside `main.py` |
| first run is slow | models are being downloaded (~4.3 GB) and the fp16 chart copy is created once |
| text in a table missing | look at `summary.json` → `tables_repaired` and `pages/pageN_*.png` to see what the layout model drew |

## 12. Known limitations

- **Formulas** are off (`use_formula_recognition: false`): equations come out as plain OCR text, not LaTeX. The thesis
  has 153 formula blocks. On the 16 GB card it can be turned on in a separate config.
- **Large bold titles** sometimes lose their spaces ("MeridianBankLimited") — a recognition-model limitation.
- **Thesis:** 9 lines still not placed by the layout model (they are in the `.txt`); not yet checked by hand.
- **Urdu / Arabic script** is not read by the configured PP-OCRv5 models; it would need a different recognition model.
- Deskew handles 0.3–5°; larger tilts need `use_doc_unwarping` or a re-scan.
