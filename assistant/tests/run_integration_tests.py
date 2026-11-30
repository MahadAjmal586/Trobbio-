"""End-to-end test: web API -> OCR -> SQLite + Chroma -> agent answers. Writes reports/integration_test_<time>.md.

    ../.venv/bin/python tests/run_integration_tests.py            (the server, app.py, must be running)
    ... --fresh       remove the test documents and their OCR cache first, so the OCR really runs again
    ... --url http://localhost:8000

Test documents (ocr/input_tests, made by ocr/tests/make_test_docs.py, values known exactly):
  test1_invoice.pdf               digital PDF (text layer)        -> no OCR expected
  test3_quarterly_report.pdf      digital PDF, 2 pages, a chart on page 1 -> OCR for the chart only
  test2_bank_statement_scan.jpg   scanned image (skew, noise, blur, JPEG q55) -> OCR
  scanned_statement.pdf           the same scan as a PDF without text layer   -> OCR of its page
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent.parent
INPUTS = HERE / "ocr" / "input_tests"
WORK = HERE / "tests" / "data"
REPORTS = HERE / "reports"

# (file, expect OCR?, strings the stored text must contain)
DOCS = [
    ("test1_invoice.pdf", False, ["INV-2026-004817", "2,520,680.60"]),
    # page 1 has a chart (a picture): its data comes from the OCR, the rest from the text layer
    ("test3_quarterly_report.pdf", True, ["5,460.0", "Indus Agro Foods", "Quarterly Revenue", "Q2 FY26", "5.02"]),
    ("test2_bank_statement_scan.jpg", True, ["Ayesha Rahman", "338,009.14", "65,000.00", "0104-7781-5520-03"]),
    ("scanned_statement.pdf", True, ["Ayesha Rahman", "338,009.14", "65,000.00"]),
]
# (question, any of these must be in the answer); numbers are compared without thousands separators
QUESTIONS = [
    ("What is the closing balance on Ayesha Rahman's bank statement?", ["338009.14"]),
    ("What was the largest withdrawal or debit on the bank statement, and what was it for?", ["65000"]),
    ("What is the total amount due on invoice INV-2026-004817?", ["2520680.60", "2520680.6"]),
    ("What interim cash dividend per share did Indus Agro Foods declare?", ["2.50", "2.5"]),
    ("According to the quarterly revenue chart, what was Indus Agro Foods' revenue in Q1 FY26?", ["4.71"]),
    ("What is the name of the CEO's pet dog?", ["could not find", "couldn't find", "not found", "no information",
                                                "not mentioned", "not available", "does not contain", "don't have",
                                                "do not have", "not provided", "unable to find"]),
]


def plain(s: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", s).lower()


def make_scanned_pdf() -> Path:
    """The scanned image as a PDF without a text layer (a typical scanner PDF)."""
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / "scanned_statement.pdf"
    if not out.exists():
        from PIL import Image  # pillow comes with the OCR environment; fall back to an existing copy

        Image.open(INPUTS / "test2_bank_statement_scan.jpg").convert("RGB").save(out)
    return out


def source(name: str) -> Path:
    return make_scanned_pdf() if name == "scanned_statement.pdf" else INPUTS / name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds to wait for OCR + indexing")
    args = ap.parse_args()
    api = httpx.Client(base_url=args.url, timeout=900)
    sys.path.insert(0, str(HERE))
    import ocr_bridge

    t_start = time.time()
    status0 = api.get("/api/status").json()
    checks: list[tuple[str, bool, str]] = []

    if args.fresh:  # forget the test documents and their OCR results
        hashes = {ocr_bridge.file_hash(source(n)) for n, _, _ in DOCS}
        for d in api.get("/api/documents").json():
            if d["sha256"] in hashes:
                api.delete(f"/api/documents/{d['id']}")
        for h in hashes:
            for f in ocr_bridge.CACHE_DIR.glob(f"{h}*.json"):
                f.unlink()

    ids = {}
    for name, _, _ in DOCS:
        with open(source(name), "rb") as f:
            r = api.post("/api/upload", files={"file": (name, f)})
        ok = r.status_code == 200
        checks.append((f"upload {name}", ok, r.text[:200] if not ok else f"id {r.json()['id']}"))
        if ok:
            ids[name] = r.json()["id"]

    deadline = time.time() + args.timeout
    docs = {}
    while time.time() < deadline:
        docs = {d["id"]: d for d in api.get("/api/documents").json()}
        if all(docs.get(i, {}).get("status") in ("done", "failed") for i in ids.values()):
            break
        time.sleep(5)
    t_indexed = time.time()

    for name, want_ocr, must in DOCS:
        if name not in ids:
            continue
        d = api.get(f"/api/documents/{ids[name]}").json()
        docs[ids[name]] = d
        checks.append((f"{name}: indexed", d["status"] == "done", d.get("error") or d["status"]))
        if d["status"] != "done":
            continue
        n_ocr = d["ocr_pages"] or 0
        checks.append((f"{name}: OCR used = {want_ocr}", (n_ocr > 0) == want_ocr,
                       f"{n_ocr} of {d['pages']} page(s) by OCR, device {d['ocr_device']}"))
        text = "\n".join(p["text"] for p in d["page_texts"])
        for s in must:
            checks.append((f"{name}: text contains '{s}'", plain(s) in plain(text), ""))
        checks.append((f"{name}: chunks in Chroma", (d["chunks"] or 0) > 0, f"{d['chunks']} chunk(s)"))

    answers = []
    for q, any_of in QUESTIONS:
        t0 = time.time()
        r = api.post("/api/ask", json={"question": q, "thread_id": f"test-{time.time()}"})
        a = r.json().get("answer", r.text) if r.status_code == 200 else f"HTTP {r.status_code}: {r.text[:200]}"
        secs = time.time() - t0
        ok = any(plain(x) in plain(a) for x in any_of)
        answers.append((q, a, secs, ok))
        checks.append((f"agent: {q}", ok, f"{secs:.1f} s"))

    status1 = api.get("/api/status").json()
    passed = sum(ok for _, ok, _ in checks)
    REPORTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M")
    L = [f"# Integration test {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"**{passed} / {len(checks)} checks passed** · fresh OCR: {'yes' if args.fresh else 'no (cache allowed)'} · "
         f"OCR + indexing {t_indexed - t_start:.0f} s · total {time.time() - t_start:.0f} s", "",
         f"Models: {status0['llm']} + {status0['embeddings']} · GPU free at start {status0['gpu_free_mb']} MB, "
         f"at the end {status1['gpu_free_mb']} MB (OCR uses the GPU from {status0['ocr_gpu_needs_mb']} MB free)", "",
         "## Documents", "", "| document | status | pages | by OCR | OCR device | chunks | seconds |",
         "|---|---|---:|---:|---|---:|---:|"]
    for name, _, _ in DOCS:
        d = docs.get(ids.get(name), {})
        L.append(f"| {name} | {d.get('status')} | {d.get('pages')} | {d.get('ocr_pages')} | {d.get('ocr_device') or '-'} | "
                 f"{d.get('chunks')} | {d.get('seconds')} |")
    L += ["", "## Checks", "", "| | check | detail |", "|---|---|---|"]
    L += [f"| {'PASS' if ok else '**FAIL**'} | {c} | {det} |" for c, ok, det in checks]
    L += ["", "## Agent answers", ""]
    for q, a, secs, ok in answers:
        L += [f"**Q:** {q}  ({secs:.1f} s, {'PASS' if ok else 'FAIL'})", "", "> " + a.replace("\n", "\n> "), ""]
    report = REPORTS / f"integration_test_{stamp}.md"
    report.write_text("\n".join(L) + "\n", encoding="utf-8")
    (REPORTS / f"integration_test_{stamp}.json").write_text(json.dumps(
        {"checks": checks, "answers": answers, "documents": docs}, ensure_ascii=False, indent=1, default=str))
    print("\n".join(L))
    print(f"\nreport: {report}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
