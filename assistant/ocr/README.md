# OCR (PP-StructureV3 on the GPU)

1. Put PDFs or images (pdf, png, jpg, jpeg, bmp, tif, tiff, webp) in `input/`.
2. Run `./run_ocr.sh` (all files) or `./run_ocr.sh --only file.pdf`.
3. Results go to `output/<document name>/`:
   - `.md`: the whole document as Markdown
   - `.txt`: plain text, plus any text the layout model missed
   - `.docx`: a Word copy
   - `_tables.xlsx`: every table, with numbers stored as real numbers so Excel can calculate with them
   - `tables/`: each table as CSV and HTML
   - `pages/`: raw JSON and layout pictures for each page
   - `summary.json`: pages, blocks found, tables, time, unplaced lines

   `output/run_report.md` summarises the whole run.

Settings (GPU or CPU, which modules are on, which models) are in `config.yaml`.
Tests: `tests/make_test_docs.py` builds the 3 financial test documents, and `tests/evaluate.py` scores the output and
writes `output/test_report.md`.

Note: the collector and this OCR both use the 4 GB GPU. Pause the collector before large OCR jobs.
