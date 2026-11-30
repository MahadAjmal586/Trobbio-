"""output/run_report.md (+ .json): one row per document of the run."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def write_run_report(rows: list[dict], out_root: Path, device: str, gpu_peak: str) -> None:
    (out_root / "run_report.json").write_text(json.dumps({"device": device, "gpu_peak": gpu_peak, "documents": rows},
                                                         indent=2))
    lines = [f"# OCR run — {datetime.now():%d %b %Y, %I:%M %p}", "",
             f"Device: `{device}` · peak GPU memory: {gpu_peak}", "",
             "| Document | Pages | Time | Tables (ruled / borderless / chart) | Repaired | Charts read | Unplaced lines "
             "| Status |",
             "|---|---:|---:|---|---:|---:|---:|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['document']} | | | | | | | **failed:** {r['error']} |")
            continue
        k = r["tables_by_kind"]
        status = "ok" if not r["page_errors"] else f"{len(r['page_errors'])} page(s) failed"
        lines.append(f"| [{r['document']}]({Path(r['output_folder']).name}/) | {r['pages']} | {r['seconds']} s "
                     f"| {k['table']} / {k['borderless']} / {k['chart']} | {len(r['tables_repaired'])} "
                     f"| {r['charts_read']}/{r['charts_found']} | {r['unplaced_text_lines']} | {status} |")
    details = [r for r in rows if "error" not in r and (r["tables_repaired"] or r["page_errors"] or r["pages_deskewed"])]
    if details:
        lines += ["", "## Notes", ""]
        for r in details:
            for note in r["tables_repaired"]:
                lines.append(f"- {r['document']}, {note}")
            for page, angle in r["pages_deskewed"].items():
                lines.append(f"- {r['document']}, page {page}: straightened by {angle}°")
            for page, err in r["page_errors"].items():
                lines.append(f"- {r['document']}, page {page}: **not read** ({err})")
    (out_root / "run_report.md").write_text("\n".join(lines) + "\n")


def gpu_peak_mb() -> str:
    try:
        import paddle

        if paddle.device.cuda.device_count() == 0:
            return "n/a"
        return f"{paddle.device.cuda.max_memory_allocated() / 2**20:.0f} MB allocated by Paddle"
    except Exception:
        return "n/a"
