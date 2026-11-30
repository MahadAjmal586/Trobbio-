"""Document OCR with PP-StructureV3 (PaddleOCR 3.x).

Reads every document in the input folder (PDF, PNG, JPG, JPEG, BMP, TIF, TIFF, WEBP) and writes, for each one, a
folder output/<document name>/:

  <name>.md            the whole document as Markdown (headings, paragraphs, tables as HTML, charts as data tables)
  <name>.txt           plain text in reading order (plus text inside figures)
  <name>.docx          the same content as a Word document
  <name>_tables.xlsx   every table, one sheet each, numbers stored as numbers
  tables/              each table also as .csv and .html (..._borderless = label/value block, ..._chart = chart data)
  pages/               PP-StructureV3's result per page (.json) and layout pictures (.png)
  imgs/                pictures and charts cut out of the document
  summary.json         pages, blocks by type, tables, repairs, charts, time, unplaced text lines

and output/run_report.md (+ .json) for the whole run.

Run:  ./run_ocr.sh                         (local, GPU through bumblebee's optirun)
      ./run_ocr.sh --only test1_invoice.pdf
      docker compose run --rm ocr          (see README.md)
"""
import argparse
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import yaml

from dococr.pages import SUPPORTED
from dococr.report import write_run_report

ROOT = Path(__file__).resolve().parent


def load_config(path: Path | None = None) -> dict:
    path = path or Path(os.environ.get("OCR_CONFIG", ROOT / "config.yaml"))
    return yaml.safe_load(Path(path).read_text()) or {}


def _resolve(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _in_worker(fn, *args):
    """Run fn in a fresh process. When it exits, every byte of GPU memory it used is returned: Paddle keeps its
    models' memory until the process ends, and the OCR and chart models do not fit on a 4 GB card together."""
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as ex:
        return ex.submit(fn, *args).result()


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="   %(message)s")


def ocr_phase(cfg: dict, docs: list[Path], out_root: Path) -> list[dict]:
    """Phase 1 (worker process): PP-StructureV3 on every document."""
    _setup_logging()
    device = cfg.get("device", "gpu:0")
    if str(device).startswith("gpu"):
        import paddle

        if not paddle.device.is_compiled_with_cuda() or paddle.device.cuda.device_count() == 0:
            raise SystemExit("GPU requested but Paddle cannot see it. Run through ./run_ocr.sh (optirun), give the "
                             "container the GPU (--gpus all), or set device: cpu in config.yaml.")
    from paddleocr import PPStructureV3

    from dococr.document import Options, process
    from dococr.report import gpu_peak_mb

    print(f"Loading PP-StructureV3 on {device} ...")
    t0 = time.perf_counter()
    kwargs = {"device": device, **(cfg.get("pipeline") or {}), **(cfg.get("models") or {})}
    kwargs["use_chart_recognition"] = False  # charts are read in phase 2 (see dococr/charts.py)
    pipeline = PPStructureV3(**kwargs)
    print(f"Loaded in {time.perf_counter() - t0:.1f} s. {len(docs)} document(s) to process.")

    opts = Options.from_config(cfg)
    rows = []
    for doc in docs:
        print(f"-> {doc.name}")
        try:
            s = process(pipeline, doc, out_root, opts)
            print(f"   {s['pages']} page(s), {s['tables']} table(s), {s['charts_found']} chart(s), {s['seconds']} s "
                  f"-> {s['output_folder']}/")
        except Exception as e:  # one bad file must not stop the rest
            s = {"document": doc.name, "error": f"{type(e).__name__}: {str(e)[:300]}".replace("\n", " ")}
            print(f"   FAILED: {s['error']}")
        rows.append(s)
    for r in rows:
        r["gpu_peak"] = gpu_peak_mb()
    return rows


def chart_phase(cfg: dict, rows: list[dict]) -> list[dict]:
    """Phase 2 (worker process, GPU now empty): PP-Chart2Table on every chart found in phase 1."""
    _setup_logging()
    from dococr.charts import ChartReader
    from dococr.compat import patch_paddlex
    from dococr.document import add_chart_tables

    patch_paddlex()
    ccfg = cfg.get("charts") or {}
    todo = [r for r in rows if r.get("charts_found")]
    print(f"Reading {sum(r['charts_found'] for r in todo)} chart(s) with PP-Chart2Table ...")
    reader = ChartReader(device=ccfg.get("device", cfg.get("device", "gpu:0")), model_dir=ccfg.get("model_dir"))
    for r in todo:
        add_chart_tables(r, reader)
        print(f"   {r['document']}: {r['charts_read']}/{r['charts_found']} chart(s) read")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="process only these file names from the input folder")
    ap.add_argument("--input", help="input folder (default: input_dir in config.yaml)")
    ap.add_argument("--output", help="output folder (default: output_dir in config.yaml)")
    ap.add_argument("--config", type=Path, help="config file (default: config.yaml, or $OCR_CONFIG)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    in_dir = _resolve(args.input or cfg.get("input_dir", "input"))
    out_root = _resolve(args.output or cfg.get("output_dir", "output"))
    out_root.mkdir(parents=True, exist_ok=True)
    docs = sorted(p for p in in_dir.iterdir()
                  if p.suffix.lower() in SUPPORTED and (not args.only or p.name in args.only)) if in_dir.is_dir() else []
    if not docs:
        print(f"No documents in {in_dir} (supported: {', '.join(sorted(SUPPORTED))})")
        return 1

    try:
        rows = _in_worker(ocr_phase, cfg, docs, out_root)
    except SystemExit as e:
        print(e)
        return 2
    gpu_peak = next((r.pop("gpu_peak") for r in rows if "gpu_peak" in r), "n/a")
    for r in rows:
        r.pop("gpu_peak", None)

    ok = [r for r in rows if "error" not in r]
    if (cfg.get("charts") or {}).get("enabled", True) and any(r["charts_found"] for r in ok):
        try:
            done = {r["document"]: r for r in _in_worker(chart_phase, cfg, ok)}
            rows = [done.get(r["document"], r) for r in rows]
        except Exception as e:  # charts are extra: the OCR output is already complete
            print(f"   Chart pass failed, charts are kept as pictures only: {type(e).__name__}: {str(e)[:300]}")
    write_run_report(rows, out_root, cfg.get("device", "gpu:0"), gpu_peak)
    print(f"Run report: {out_root / 'run_report.md'}")
    return 0 if all("error" not in r for r in rows) else 3


if __name__ == "__main__":
    sys.exit(main())
