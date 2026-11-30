"""Scores every checkpoint of a run and exports the best one as a ready-to-use model.

    python evaluate.py --run all30h            (or sunojano)    score new checkpoints, export the best
    python evaluate.py --run all30h --watch                     keep doing that while training runs (every 10 min)

A VITS model's training losses say little about how good it sounds (they are GAN losses), so each checkpoint is
judged on what matters, using the held-out eval clips (never trained on):
  CER          the checkpoint reads each eval sentence aloud, Whisper (medium) transcribes it, and the character error
               rate against the sentence is measured: is every word said, and said clearly? (lower = better)
  similarity   ECAPA speaker-embedding cosine between the synthetic and the real recording of the same speaker:
               does it sound like the target voice? (higher = better)
The base MMS model is scored too ("base"), as the reference point. Best = lowest CER; within 0.5 % CER the higher
similarity wins. Results: work/runs/<run>/eval_results.md; best model: work/runs/<run>/best_model/ (loadable with
transformers.VitsModel, plus samples/ with example audio).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from urdu_text import _fold, for_synthesis

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor" / "finetune-hf-vits"
BASE = "facebook/mms-tts-urd-script_arabic"  # the untouched MMS Urdu model, as reference
SR = 16_000
DEMO = ["آج موسم بہت خوشگوار ہے اور درجہ حرارت 25 ڈگری ہے",
        "پاکستان کی آبادی تقریباً 24 کروڑ ہے",
        "ڈالر کی قیمت میں 1.5 روپے کا اضافہ ہوا ہے",
        "یہ کہانی 1990 میں شروع ہوئی تھی"]


def strip_weight_norm(module: torch.nn.Module) -> None:
    from torch.nn.utils import parametrize

    for m in list(module.modules()):
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        elif hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            torch.nn.utils.remove_weight_norm(m)


def export(checkpoint: Path, run_dir: Path, out: Path) -> None:
    """accelerate checkpoint (training model, weight norm on) -> plain transformers VitsModel folder."""
    from safetensors.torch import load_file

    sys.path.insert(0, str(VENDOR))
    from utils import VitsConfig, VitsModelForPreTraining  # finetune-hf-vits' training model

    state = load_file(str(checkpoint / "model.safetensors"))
    config = VitsConfig.from_pretrained(run_dir)
    if "embed_speaker.weight" in state:  # multi-speaker: trust the weights over the saved config
        config.num_speakers, config.speaker_embedding_size = state["embed_speaker.weight"].shape
    model = VitsModelForPreTraining(config)
    # the training script adds these weight norms after building the model (run_vits_finetuning.py, step 8):
    # repeat it so the checkpoint's weight names (weight_g / weight_v) match
    model.decoder.apply_weight_norm()
    for flow in model.flow.flows:
        torch.nn.utils.weight_norm(flow.conv_pre)
        torch.nn.utils.weight_norm(flow.conv_post)
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("discriminator.")]
    if missing:
        raise RuntimeError(f"{checkpoint.name}: weights missing from checkpoint: {missing[:5]} ...")
    # remove only the weight norms added above: the WaveNet layers have weight norm as part of the architecture,
    # and stripping it there makes VitsModel.from_pretrained re-initialise them at random
    for m in [model.decoder] + [c for flow in model.flow.flows for c in (flow.conv_pre, flow.conv_post)]:
        strip_weight_norm(m)
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        from transformers import VitsModel

        vits, info = VitsModel.from_pretrained(tmp, output_loading_info=True)
        if info["missing_keys"]:
            raise RuntimeError(f"{checkpoint.name}: export lost weights: {info['missing_keys'][:5]} ...")
        vits.save_pretrained(out)
    for f in run_dir.iterdir():  # tokenizer + feature extractor saved by the training script
        if f.name.startswith(("tokenizer", "vocab", "special_tokens", "preprocessor")):
            shutil.copy(f, out / f.name)


class Judge:
    def __init__(self, device: str):
        from faster_whisper import WhisperModel
        from speechbrain.inference.speaker import EncoderClassifier

        self.device = device
        self.asr = WhisperModel("medium", device=device, compute_type="int8_float16" if device == "cuda" else "int8")
        self.spk = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                  savedir=str(HERE / "work" / "models" / "ecapa"), run_opts={"device": device})

    def cer(self, audio: np.ndarray, reference: str) -> float:
        segs, _ = self.asr.transcribe(audio.astype(np.float32), language="ur", beam_size=5, without_timestamps=True)
        hyp = for_synthesis(" ".join(s.text for s in segs))  # digits Whisper writes -> words, same alphabet
        ref, hyp = _fold(reference).replace(" ", ""), _fold(hyp).replace(" ", "")
        return edit_distance(ref, hyp) / max(1, len(ref))

    def embedding(self, audio: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            e = self.spk.encode_batch(torch.from_numpy(audio.astype(np.float32))[None].to(self.device)).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


@torch.no_grad()
def synthesize(model, tokenizer, text: str, speaker_id: int | None, device: str, seed: int = 0) -> np.ndarray:
    torch.manual_seed(seed)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    kwargs = {"speaker_id": speaker_id} if speaker_id is not None and model.config.num_speakers > 1 else {}
    return model(**inputs, **kwargs).waveform[0].float().cpu().numpy()


def score(model_dir, items: list[dict], judge: Judge, device: str) -> dict:
    from transformers import VitsModel, VitsTokenizer

    model = VitsModel.from_pretrained(model_dir).to(device).eval()
    tok = VitsTokenizer.from_pretrained(model_dir)
    cers, sims = [], []
    for it in items:
        wav = synthesize(model, tok, it["text"], it["speaker_id"], device)
        cers.append(judge.cer(wav, it["text"]))
        sims.append(float(judge.embedding(wav) @ it["ref_emb"]))
    del model
    torch.cuda.empty_cache()
    return {"cer": float(np.mean(cers)), "similarity": float(np.mean(sims)), "n": len(items)}


def write_report(run_dir: Path, results: dict, best: str | None) -> None:
    rows = sorted(results.items(), key=lambda kv: (kv[0] != "base", int(kv[0].split("-")[-1]) if kv[0] != "base" else 0))
    lines = [f"# Evaluation: {run_dir.name}", "", "CER: Whisper-medium character error rate of the synthetic speech "
             "(lower = clearer). Similarity: ECAPA voice similarity to the real speaker (higher = closer).", "",
             "| checkpoint | CER | similarity |", "|---|---:|---:|"]
    lines += [f"| {k}{' **← best**' if k == best else ''} | {v['cer'] * 100:.1f} % | {v['similarity']:.3f} |" for k, v in rows]
    (run_dir / "eval_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "eval_results.json").write_text(json.dumps(results, indent=1))
    print("\n".join(lines), flush=True)


def evaluate_once(run: str, n_items: int, device: str, judge: Judge | None) -> Judge:
    from datasets import load_from_disk

    run_dir = HERE / "work" / "runs" / run
    data = load_from_disk(str(HERE / "work" / "data" / run / "hf"))["eval"]
    judge = judge or Judge(device)
    picks = data.select(range(min(n_items, len(data))))
    items = [{"text": r["text"], "speaker_id": r["speaker_id"],
              "ref_emb": judge.embedding(np.asarray(r["audio"]["array"], dtype=np.float32))} for r in picks]
    res_file = run_dir / "eval_results.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else {}
    if "base" not in results:
        print("scoring the base MMS model ...", flush=True)
        results["base"] = score(BASE, [{**it, "speaker_id": None} for it in items], judge, device)
    for ckpt in sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1])):
        if ckpt.name in results or not (ckpt / "model.safetensors").exists():
            continue
        print(f"scoring {ckpt.name} ...", flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            export(ckpt, run_dir, Path(tmp))
            results[ckpt.name] = score(Path(tmp), items, judge, device)
        res_file.write_text(json.dumps(results, indent=1))
    trained = {k: v for k, v in results.items() if k != "base"}
    best = None
    if trained:
        low = min(v["cer"] for v in trained.values())
        best = max((k for k, v in trained.items() if v["cer"] <= low + 0.005), key=lambda k: trained[k]["similarity"])
        marker = run_dir / "best_model" / "CHECKPOINT"
        if not marker.exists() or marker.read_text().strip() != best:
            out = run_dir / "best_model"
            shutil.rmtree(out, ignore_errors=True)
            export(run_dir / best, run_dir, out)
            marker.write_text(best + "\n")
            demo_samples(out, device)
    write_report(run_dir, results, best)
    return judge


def demo_samples(model_dir: Path, device: str) -> None:
    from transformers import VitsModel, VitsTokenizer

    model = VitsModel.from_pretrained(model_dir).to(device).eval()
    tok = VitsTokenizer.from_pretrained(model_dir)
    (model_dir / "samples").mkdir(exist_ok=True)
    speakers = range(min(model.config.num_speakers, 5)) if model.config.num_speakers > 1 else [None]
    for s in speakers:
        for i, text in enumerate(DEMO):
            wav = synthesize(model, tok, for_synthesis(text), s, device)
            sf.write(model_dir / "samples" / f"{'' if s is None else f'spk{s}_'}demo{i + 1}.wav", wav, SR)
    del model
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="all30h or sunojano")
    ap.add_argument("--items", type=int, default=40, help="eval sentences per checkpoint")
    ap.add_argument("--watch", action="store_true", help="re-check for new checkpoints every 10 minutes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    judge = None
    while True:
        judge = evaluate_once(args.run, args.items, args.device, judge)
        if not args.watch:
            break
        time.sleep(600)


if __name__ == "__main__":
    main()
