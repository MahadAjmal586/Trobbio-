"""Training progress page for one run: work/runs/<run>/progress.html (open in a browser) + progress.md (text).

    .venv/bin/python progress_report.py --run all30h        (or sunojano)

Run every 5 minutes by the systemd timer tts-progress.timer; the laptop pulls progress.md every 30 minutes.
Shows: progress bar, epoch, step, speed, ETA, loss curves (TensorBoard logs), checkpoints, checkpoint scores
(eval_results.json), GPU share (gpu.json from gpu_governor.py), service state, restarts and recent errors.
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CURVES = [("train_summed_losses", "total generator loss"), ("train_loss_mel", "mel loss (sound quality)"),
          ("train_loss_disc", "discriminator loss"), ("train_loss_kl", "KL loss")]
ERROR_RE = re.compile(r"Traceback|Error:|error:|CUDA out of memory|Killed|nan loss", re.I)
STEPS_RE = re.compile(r"Steps:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.]+)(it/s|s/it)(.*?)\]")


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def read_tail(path: Path, nbytes: int = 3_000_000) -> str:
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - nbytes))
        return f.read().decode("utf-8", "ignore").replace("\r", "\n")


def scalars(run_dir: Path) -> dict[str, list[tuple[int, float]]]:
    """All TensorBoard scalar series of the run, merged over restarts (the newest value per step wins)."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return {}
    out: dict[str, dict[int, float]] = {}
    files = sorted(glob.glob(str(run_dir / "runs" / "**" / "events.out*"), recursive=True), key=lambda f: Path(f).stat().st_mtime)
    for f in files:
        try:
            ea = EventAccumulator(f, size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ea.Tags().get("scalars", []):
                for e in ea.Scalars(tag):
                    out.setdefault(tag, {})[e.step] = e.value
        except Exception:
            continue
    return {k: sorted(v.items()) for k, v in out.items()}


def smooth(points: list[tuple[int, float]], n: int = 300) -> list[tuple[int, float]]:
    if len(points) <= n:
        return points
    size = math.ceil(len(points) / n)
    return [(points[i + size // 2 if i + size // 2 < len(points) else i][0],
             sum(v for _, v in points[i:i + size]) / len(points[i:i + size])) for i in range(0, len(points), size)]


def svg_chart(points: list[tuple[int, float]], title: str, max_step: int) -> str:
    w, h, pad = 460, 180, 36
    if len(points) < 2:
        return f'<div class="chart"><b>{html.escape(title)}</b><p class="muted">not enough data yet</p></div>'
    pts = smooth(points)
    vals = [v for _, v in pts]
    lo, hi = min(vals), max(vals)
    hi = hi if hi > lo else lo + 1
    sx = lambda s: pad + (w - pad - 8) * s / max(1, max_step)
    sy = lambda v: h - pad + 6 - (h - pad - 4) * (v - lo) / (hi - lo)
    path = " ".join(f"{'M' if i == 0 else 'L'}{sx(s):.1f},{sy(v):.1f}" for i, (s, v) in enumerate(pts))
    return (f'<div class="chart"><b>{html.escape(title)}</b> <span class="muted">now {vals[-1]:.3f}</span>'
            f'<svg viewBox="0 0 {w} {h}" width="100%"><line x1="{pad}" y1="{h - pad + 6}" x2="{w - 8}" y2="{h - pad + 6}" class="axis"/>'
            f'<line x1="{pad}" y1="2" x2="{pad}" y2="{h - pad + 6}" class="axis"/>'
            f'<text x="2" y="12" class="lbl">{hi:.2f}</text><text x="2" y="{h - pad + 6}" class="lbl">{lo:.2f}</text>'
            f'<text x="{pad}" y="{h - 8}" class="lbl">0</text><text x="{w - 60}" y="{h - 8}" class="lbl">{max_step:,} steps</text>'
            f'<path d="{path}" class="line"/></svg></div>')


def hms(s: float) -> str:
    s = int(s)
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def collect(run: str) -> dict:
    runs = HERE / "work" / "runs"
    run_dir, log = runs / run, runs / f"{run}.log"
    cfg = json.loads((runs / f"{run}.json").read_text()) if (runs / f"{run}.json").exists() else {}
    text = read_tail(log)
    d: dict = {"run": run, "host": sh("hostname"), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "max_steps": cfg.get("max_steps", 0), "save_steps": cfg.get("save_steps", 0),
               "batch": f'{cfg.get("per_device_train_batch_size")} x {cfg.get("gradient_accumulation_steps", 1)}'}
    m = list(STEPS_RE.finditer(text))
    if m:
        last = m[-1]
        d.update(step=int(last.group(1)), max_steps=int(last.group(2)))
        rate = float(last.group(5))
        d["it_s"] = rate if last.group(6) == "it/s" else 1 / rate
        d["losses"] = dict(re.findall(r"(step_loss\w*)=([-\d.e]+)", last.group(7)))
    else:
        d.update(step=0)
    ex = re.findall(r"Num examples = (\d+)", text) or re.findall(r"Num examples = (\d+)", sh(f"grep -a 'Num examples' '{log}' | tail -1"))
    d["examples"] = int(ex[-1]) if ex else None
    if d["examples"]:
        bs = cfg.get("per_device_train_batch_size", 16) * cfg.get("gradient_accumulation_steps", 1)
        d["steps_per_epoch"] = math.ceil(d["examples"] / bs)
        d["epoch"] = d["step"] / d["steps_per_epoch"]
        d["epochs_total"] = d["max_steps"] / d["steps_per_epoch"]
    d["pct"] = 100 * d["step"] / d["max_steps"] if d["max_steps"] else 0
    if d.get("it_s"):
        d["eta_s"] = (d["max_steps"] - d["step"]) / d["it_s"]
    d["log_age_s"] = time.time() - log.stat().st_mtime if log.exists() else None
    # checkpoints
    d["checkpoints"] = [(p.name, time.strftime("%d %b %H:%M", time.localtime(p.stat().st_mtime)))
                        for p in sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))]
    # scores
    res = run_dir / "eval_results.json"
    d["scores"] = json.loads(res.read_text()) if res.exists() else {}
    marker = run_dir / "best_model" / "CHECKPOINT"
    d["best"] = marker.read_text().strip() if marker.exists() else None
    # GPU + services
    gpu = runs / f"{run}.gpu.json"
    d["gpu"] = json.loads(gpu.read_text()) if gpu.exists() else {}
    d["gpu_card"] = sh("/usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu "
                       "--format=csv,noheader")
    d["services"] = {s: sh(f"systemctl is-active {s}") for s in ("tts-train", "tts-eval")}
    d["restarts"] = sh("systemctl show -p NRestarts --value tts-train")
    d["since"] = sh("systemctl show -p ActiveEnterTimestamp --value tts-train")
    # errors: in the training log (latest 3 MB) and the scoring log
    # only errors since the current training process started (marker printed by gpu_governor at start-up);
    # older ones are counted, not listed, so a fixed problem does not keep raising alarms
    is_err = lambda l: ERROR_RE.search(l) and "Warning" not in l and not l.startswith("Steps:")
    starts = [m.start() for m in re.finditer(r"\[gpu-governor [^\]]+\] card", text)]
    n_starts = sh(f"grep -ac '\\[gpu-governor .*\\] card' '{log}'")  # whole log, not only the tail
    cut = starts[-1] if starts else 0
    d["old_errors"] = sum(1 for l in text[:cut].split("\n") if is_err(l))
    d["process_starts"] = int(n_starts) if n_starts.isdigit() else len(starts)
    errs = [l.strip()[:220] for l in text[cut:].split("\n") if is_err(l)]
    eval_text = read_tail(runs / f"{run}-eval.log", 300_000)
    eval_text = eval_text[eval_text.rfind("=== restarted"):] if "=== restarted" in eval_text else eval_text
    errs += ["[scoring] " + l.strip()[:200] for l in eval_text.split("\n")
             if is_err(l) or "newly initialized" in l]
    d["errors"] = errs[-12:]
    temp = d["gpu_card"].split(",")[-1].strip() if d["gpu_card"] else ""
    d["gpu_temp"] = int(temp) if temp.isdigit() else None
    d["eval_last"] = [l for l in eval_text.split("\n") if l.startswith(("scoring", "==="))][-3:]
    du = shutil.disk_usage(HERE)
    d["disk_free_gb"] = du.free / 1e9
    d["curves"] = scalars(run_dir)
    return d


def status_line(d: dict) -> str:
    bad = d["services"].get("tts-train") != "active" or (d["log_age_s"] or 0) > 900
    if bad:
        return "PROBLEM: training is not running or its log has not moved for over 15 minutes"
    if d["step"] >= d["max_steps"] > 0:
        return "FINISHED"
    return "RUNNING"


def to_markdown(d: dict) -> str:
    L = [f"# Training report: {d['run']} on {d['host']}", "", f"Updated {d['time']} · status: **{status_line(d)}**", "",
         "## Progress", "",
         f"- step **{d['step']:,} / {d['max_steps']:,}** ({d['pct']:.1f} %)"]
    if d.get("epoch") is not None:
        L.append(f"- epoch **{d['epoch']:.1f} / {d['epochs_total']:.0f}** ({d['steps_per_epoch']} steps per epoch, "
                 f"{d['examples']:,} training clips, batch {d['batch']})")
    if d.get("it_s"):
        L.append(f"- speed {d['it_s']:.2f} steps/s · time left about **{hms(d['eta_s'])}** "
                 f"(finish about {time.strftime('%d %b %H:%M', time.localtime(time.time() + d['eta_s']))})")
    if d["log_age_s"] is not None:
        L.append(f"- log last written {int(d['log_age_s'])} s ago")
    L.append(f"- service tts-train: {d['services'].get('tts-train')} (since {d['since']}; automatic restarts: {d['restarts']}) · "
             f"tts-eval: {d['services'].get('tts-eval')}")
    if d.get("losses"):
        L += ["", "## Latest losses", "", " · ".join(f"{k.replace('step_loss_', '').replace('step_loss', 'total')} {v}"
                                                   for k, v in d["losses"].items())]
    L += ["", "## Checkpoints (saved every " + f"{d['save_steps']:,} steps)", ""]
    L += [f"- {n} ({t})" for n, t in d["checkpoints"]] or ["- none yet"]
    L += ["", "## Checkpoint scores", "", "CER = Whisper character error rate of the synthetic speech (lower = clearer); "
          "similarity = voice match to the real speaker (higher = closer).", "",
          "| model | CER | similarity |", "|---|---:|---:|"]
    for k, v in sorted(d["scores"].items(), key=lambda kv: -1 if kv[0] == "base" else int(kv[0].split("-")[1])):
        L.append(f"| {k}{' ← best' if k == d['best'] else ''} | {v['cer'] * 100:.1f} % | {v['similarity']:.3f} |")
    if d["eval_last"]:
        L += ["", "scorer: " + " / ".join(d["eval_last"])]
    g = d["gpu"]
    L += ["", "## GPU", "", f"- card: {d['gpu_card']} (used MiB, total MiB, load, °C)"]
    if g:
        L.append(f"- our share: **{g.get('share', 0):.0%}** ({g.get('mode')}) · ours {g.get('ours_gb')} GB · other programs "
                 f"{g.get('others_gb')} GB · share switches {g.get('switches')} · batches skipped (out of memory) "
                 f"{g.get('oom_skipped_batches')}")
    L.append(f"- disk free: {d['disk_free_gb']:.0f} GB")
    if d.get("gpu_temp") is not None and d["gpu_temp"] >= 87:
        L.append(f"- **GPU temperature {d['gpu_temp']} °C**: close to where the card slows itself down (about 90 °C)")
    L += ["", "## Errors since the current training start", ""] + ([f"    {e}" for e in d["errors"]] or ["none"])
    L.append(f"\n(training process starts seen in the log: {d['process_starts']}; error lines before the current start: "
             f"{d['old_errors']})")
    return "\n".join(L) + "\n"


def to_html(d: dict) -> str:
    md = html.escape(to_markdown(d))
    charts = "".join(svg_chart(d["curves"].get(tag, []), title, d["max_steps"]) for tag, title in CURVES)
    eta = f" · about {hms(d['eta_s'])} left" if d.get("eta_s") else ""
    ep = f"epoch {d['epoch']:.1f} of {d['epochs_total']:.0f} · " if d.get("epoch") is not None else ""
    ticks = "".join(f'<div class="tick" style="left:{100 * int(n.split("-")[1]) / max(1, d["max_steps"]):.2f}%" title="{n}"></div>'
                    for n, _ in d["checkpoints"])
    st = status_line(d)
    color = "#c0392b" if st.startswith("PROBLEM") else "#2e7d32"
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="300">
<title>{d['run']} training</title><style>
body{{font:15px system-ui,sans-serif;margin:24px;max-width:1000px;color:#222;background:#fafafa}}
.bar{{position:relative;height:28px;background:#e3e3e3;border-radius:6px;overflow:hidden;margin:10px 0 4px}}
.fill{{height:100%;background:#3b7dd8}} .tick{{position:absolute;top:0;width:2px;height:100%;background:#173a6b}}
.charts{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} .chart{{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px}}
.line{{fill:none;stroke:#3b7dd8;stroke-width:1.6}} .axis{{stroke:#999}} .lbl{{font-size:10px;fill:#666}} .muted{{color:#777}}
pre{{background:#fff;border:1px solid #ddd;padding:12px;white-space:pre-wrap}} .st{{color:{color};font-weight:600}}
</style></head><body>
<h2>{d['run']} on {d['host']}</h2>
<div class="st">{st}</div>
<div class="bar"><div class="fill" style="width:{d['pct']:.2f}%"></div>{ticks}</div>
<div><b>{d['pct']:.1f} %</b> · step {d['step']:,} of {d['max_steps']:,} · {ep}{len(d['checkpoints'])} checkpoints (dark marks){eta}</div>
<p class="muted">Updated {d['time']}; this page reloads every 5 minutes.</p>
<div class="charts">{charts}</div>
<pre>{md}</pre></body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    d = collect(args.run)
    out = HERE / "work" / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "progress.md").write_text(to_markdown(d), encoding="utf-8")
    (out / "progress.html").write_text(to_html(d), encoding="utf-8")
    print(to_markdown(d))


if __name__ == "__main__":
    main()
