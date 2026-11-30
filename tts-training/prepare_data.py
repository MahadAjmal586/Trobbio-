"""Builds a training set for MMS-TTS fine-tuning from the voice collector's accepted clips.

    python prepare_data.py --name sunojano --channel "Dekho Suno Jano" --single-speaker     (shehzada-lab)
    python prepare_data.py --name all30h                                                     (mahad-1)

Steps (each is cached in work/data/<name>/, so a re-run continues where it stopped):
  1. clips    accepted clips from ../data-collector/dataset*/manifest.jsonl (one channel, or all)
  2. text     subtitle text -> the model's alphabet, numbers written out the way Whisper heard them (urdu_text.py)
  3. audio    Demucs vocal separation (removes background music: Dekho Suno Jano's median voice-to-background
              ratio is only 25 dB), 16 kHz mono, silence trimmed to 0.15 s, loudness -20 LUFS, peak <= -1 dBFS
  4. voices   ECAPA speaker embeddings, clustered: --single-speaker keeps only the main narrator (guests, ads and
              co-hosts removed); otherwise every voice with >= --min-speaker-minutes becomes its own speaker id
  5. filter   1-20 s, and speaking rate (characters/second) within 3 MADs of that speaker's median, which removes
              clips whose subtitle does not match the audio (lines cut early, missing words)
  6. split    a few held-out clips per speaker for evaluation; saved as a Hugging Face dataset (load_from_disk)
A report (report.md) lists what was kept and why the rest was dropped.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from urdu_text import verbalize

HERE = Path(__file__).resolve().parent
COLLECTOR = HERE.parent / "data-collector"
SR = 16_000


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------------ 1. clips
def load_clips(channels: list[str] | None) -> list[dict]:
    rows, seen = [], set()
    for manifest in sorted(COLLECTOR.glob("dataset*/manifest.jsonl")):
        folder = manifest.parent
        for line in manifest.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["status"] != "accepted" or r["id"] in seen:
                continue
            if channels and r["channel"] not in channels:
                continue
            wav = folder / r["wav"]
            if not wav.exists():
                continue
            seen.add(r["id"])
            rows.append({"id": r["id"], "src": str(wav), "text_raw": r["text"], "heard": r.get("heard") or "",
                         "channel": r["channel"], "voice_db": r.get("voice_db"), "dataset": folder.name})
    return rows


# ------------------------------------------------------------------------------------------------------ 3. audio
class AudioCleaner:
    def __init__(self, device: str, use_demucs: bool):
        self.device = device
        self.demucs = None
        if use_demucs:
            from demucs.pretrained import get_model

            self.demucs = get_model("htdemucs").to(device).eval()

    @torch.no_grad()
    def __call__(self, src: str) -> np.ndarray:
        wav, sr = torchaudio.load(src)  # (channels, samples)
        if self.demucs is not None:
            from demucs.apply import apply_model

            x = torchaudio.functional.resample(wav, sr, self.demucs.samplerate)
            x = x.repeat(2, 1) if x.shape[0] == 1 else x[:2]
            ref = x.mean(0)
            x = (x - ref.mean()) / (ref.std() + 1e-8)
            stems = apply_model(self.demucs, x[None].to(self.device), device=self.device, progress=False)[0]
            vocals = stems[self.demucs.sources.index("vocals")].cpu() * (ref.std() + 1e-8) + ref.mean()
            wav, sr = vocals.mean(0, keepdim=True), self.demucs.samplerate
        wav = torchaudio.functional.resample(wav.mean(0), sr, SR).numpy().astype(np.float32)
        return loudness(trim(wav))


def trim(x: np.ndarray, top_db: float = 40.0, pad_s: float = 0.15) -> np.ndarray:
    hop, win = 160, 400
    if len(x) < win:
        return x
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt((frames ** 2).mean(1) + 1e-12)
    on = np.flatnonzero(20 * np.log10(rms / rms.max()) > -top_db)
    if on.size == 0:
        return x[:0]
    pad = int(pad_s * SR)
    return x[max(0, on[0] * hop - pad): min(len(x), on[-1] * hop + win + pad)]


def loudness(x: np.ndarray, target_lufs: float = -20.0, peak: float = 0.89) -> np.ndarray:
    import pyloudnorm as pyln

    if len(x) < SR // 2:
        return x
    lufs = pyln.Meter(SR).integrated_loudness(x)
    if math.isfinite(lufs):
        x = x * (10 ** ((target_lufs - lufs) / 20))
    m = np.abs(x).max()
    return x * (peak / m) if m > peak else x


# ----------------------------------------------------------------------------------------------------- 4. voices
def embed(paths: list[str], device: str, cache: Path) -> np.ndarray:
    from speechbrain.inference.speaker import EncoderClassifier

    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=str(cache),
                                         run_opts={"device": device})
    out = []
    for i, p in enumerate(paths):
        w, _ = sf.read(p, dtype="float32")
        with torch.no_grad():
            e = enc.encode_batch(torch.from_numpy(w)[None].to(device)).squeeze().cpu().numpy()
        out.append(e / (np.linalg.norm(e) + 1e-9))
        if (i + 1) % 500 == 0:
            log(f"   embeddings {i + 1}/{len(paths)}")
    return np.stack(out)


def cluster(emb: np.ndarray, threshold: float) -> np.ndarray:
    from sklearn.cluster import AgglomerativeClustering

    if len(emb) < 2:
        return np.zeros(len(emb), dtype=int)
    return AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                   distance_threshold=threshold).fit_predict(emb)


# ------------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--channel", action="append", help="only clips from this channel (repeatable)")
    ap.add_argument("--single-speaker", action="store_true", help="keep only the main voice")
    ap.add_argument("--min-speaker-minutes", type=float, default=10.0)
    ap.add_argument("--cluster-threshold", type=float, default=0.45, help="cosine distance for 'same voice'")
    ap.add_argument("--no-demucs", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval-fraction", type=float, default=0.015)
    ap.add_argument("--max-eval", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = HERE / "work" / "data" / args.name
    (out / "wavs").mkdir(parents=True, exist_ok=True)
    drops = collections.Counter()

    # 1-2. clips and text
    rows = load_clips(args.channel)
    log(f"1. {len(rows)} accepted clips from {len({r['channel'] for r in rows})} channel(s)")
    kept = []
    for r in rows:
        text, why = verbalize(r["text_raw"], r["heard"])
        if text is None:
            drops[f"text: {why}"] += 1
            continue
        r["text"] = text
        kept.append(r)
    log(f"2. text ok for {len(kept)} clips")

    # 3. audio
    cleaner = None
    for i, r in enumerate(kept):
        dst = out / "wavs" / f"{r['id']}.wav"
        r["wav"] = str(dst)
        if dst.exists():
            continue
        cleaner = cleaner or AudioCleaner(args.device, not args.no_demucs)
        try:
            sf.write(dst, cleaner(r["src"]), SR, subtype="PCM_16")
        except Exception as e:  # unreadable source: drop the clip
            log(f"   {r['id']}: {type(e).__name__}: {e}")
            r["wav"] = None
        if (i + 1) % 250 == 0:
            log(f"   audio {i + 1}/{len(kept)}")
    kept = [r for r in kept if r["wav"]]
    for r in kept:
        r["seconds"] = sf.info(r["wav"]).duration
    before = len(kept)
    kept = [r for r in kept if 1.0 <= r["seconds"] <= 20.0]
    drops["duration outside 1-20 s"] += before - len(kept)
    log(f"3. audio ready: {len(kept)} clips, {sum(r['seconds'] for r in kept) / 3600:.2f} h")

    # 4. voices
    emb_file = out / "embeddings.npz"
    ids = [r["id"] for r in kept]
    cached = dict(np.load(emb_file)) if emb_file.exists() else {}
    todo = [r for r in kept if r["id"] not in cached]
    if todo:
        new = embed([r["wav"] for r in todo], args.device, HERE / "work" / "models" / "ecapa")
        cached.update({r["id"]: e for r, e in zip(todo, new)})
        np.savez(emb_file, **cached)
    emb = np.stack([cached[i] for i in ids])
    speakers: dict[str, list[dict]] = {}
    cluster_report = []
    if args.single_speaker:
        labels = cluster(emb, args.cluster_threshold)
        sizes = collections.Counter(labels)
        main_label = sizes.most_common(1)[0][0]
        centroid = emb[labels == main_label].mean(0)
        centroid /= np.linalg.norm(centroid)
        for r, lab, e in zip(kept, labels, emb):
            if lab == main_label and float(e @ centroid) >= 0.5:
                speakers.setdefault("main", []).append(r)
            else:
                drops["other voice (not the main narrator)"] += 1
        for lab, n in sizes.most_common(8):
            secs = sum(r["seconds"] for r, l in zip(kept, labels) if l == lab)
            cluster_report.append(f"voice cluster {lab}: {n} clips, {secs / 60:.0f} min" + (" ← kept" if lab == main_label else ""))
    else:
        by_channel = collections.defaultdict(list)
        for k, r in enumerate(kept):
            by_channel[r["channel"]].append(k)
        for ch, idx in sorted(by_channel.items()):
            labels = cluster(emb[idx], args.cluster_threshold)
            for lab in sorted(set(labels)):
                members = [kept[idx[j]] for j in np.flatnonzero(labels == lab)]
                minutes = sum(r["seconds"] for r in members) / 60
                if minutes >= args.min_speaker_minutes:
                    speakers[f"{ch} #{lab}"] = members
                    cluster_report.append(f"{ch} #{lab}: {len(members)} clips, {minutes:.0f} min")
                else:
                    drops[f"voice with < {args.min_speaker_minutes:g} min of speech"] += len(members)
    log(f"4. {len(speakers)} speaker(s)")

    # 5. speaking-rate outliers (subtitle does not match the audio)
    final: dict[str, list[dict]] = {}
    for spk, members in speakers.items():
        rate = np.array([len(r["text"].replace(" ", "")) / r["seconds"] for r in members])
        med = np.median(rate)
        mad = 1.4826 * np.median(np.abs(rate - med)) + 1e-6
        ok = [r for r, x in zip(members, rate) if abs(x - med) <= 3 * mad]
        drops["speaking rate outlier (text/audio mismatch)"] += len(members) - len(ok)
        final[spk] = ok

    # 6. split and save
    from datasets import Audio, Dataset, DatasetDict

    rng = random.Random(args.seed)
    names = sorted(final)
    spk_id = {s: i for i, s in enumerate(names)}
    train, ev = [], []
    for s in names:
        members = sorted(final[s], key=lambda r: r["id"])
        rng.shuffle(members)
        k = max(1, round(args.eval_fraction * len(members)))
        ev += [(s, r) for r in members[:k]]
        train += [(s, r) for r in members[k:]]
    rng.shuffle(ev)
    train += ev[args.max_eval:]
    ev = ev[:args.max_eval]

    def ds(items):
        return Dataset.from_dict({
            "audio": [r["wav"] for _, r in items], "text": [r["text"] for _, r in items],
            "speaker_id": [spk_id[s] for s, _ in items], "speaker": [s for s, _ in items],
            "id": [r["id"] for _, r in items], "seconds": [r["seconds"] for _, r in items],
        }).cast_column("audio", Audio(sampling_rate=SR))

    DatasetDict({"train": ds(train), "eval": ds(ev)}).save_to_disk(str(out / "hf"))
    (out / "speakers.json").write_text(json.dumps(spk_id, ensure_ascii=False, indent=1), encoding="utf-8")

    hours = lambda items: sum(r["seconds"] for _, r in items) / 3600  # noqa: E731
    lines = [f"# Training data: {args.name}", "",
             f"- source: {len(rows)} accepted clips" + (f" from {', '.join(args.channel)}" if args.channel else " (all channels)"),
             f"- **train: {len(train)} clips, {hours(train):.2f} h** · eval: {len(ev)} clips, {hours(ev):.2f} h",
             f"- speakers: {len(names)} · Demucs vocal separation: {'off' if args.no_demucs else 'on'}", "",
             "## Dropped", ""] + [f"- {k}: {v}" for k, v in drops.most_common()] + ["", "## Voices", ""] + \
            [f"- {c}" for c in cluster_report]
    if not args.single_speaker:
        lines += ["", "## Speaker ids", "", "| id | speaker | clips | hours |", "|---:|---|---:|---:|"]
        lines += [f"| {spk_id[s]} | {s} | {len(final[s])} | {sum(r['seconds'] for r in final[s]) / 3600:.2f} |" for s in names]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))


if __name__ == "__main__":
    main()
