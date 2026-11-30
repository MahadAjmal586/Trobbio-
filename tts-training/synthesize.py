"""Speak Urdu text with a fine-tuned model.

    python synthesize.py --run sunojano --text "آج درجہ حرارت 25 ڈگری ہے" --out hello.wav
    python synthesize.py --run all30h --speaker 3 --text "..." --out hello.wav      (multi-speaker: pick a voice id,
                                                                                     see work/data/all30h/speakers.json)
Numbers are written out the standard way before synthesis (urdu_text.for_synthesis).
"""
import argparse
from pathlib import Path

import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

from urdu_text import for_synthesis

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--run", help="run name: uses work/runs/<run>/best_model")
ap.add_argument("--model", help="or any model folder")
ap.add_argument("--text", required=True)
ap.add_argument("--speaker", type=int)
ap.add_argument("--out", default="out.wav")
ap.add_argument("--noise-scale", type=float, default=0.667, help="lower = flatter, steadier voice")
ap.add_argument("--speed", type=float, default=1.0)
args = ap.parse_args()

model_dir = Path(args.model) if args.model else HERE / "work" / "runs" / args.run / "best_model"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = VitsModel.from_pretrained(model_dir).to(device).eval()
tok = VitsTokenizer.from_pretrained(model_dir)
model.noise_scale = args.noise_scale
model.speaking_rate = args.speed
text = for_synthesis(args.text)
inputs = tok(text, return_tensors="pt").to(device)
kwargs = {"speaker_id": args.speaker} if args.speaker is not None and model.config.num_speakers > 1 else {}
with torch.no_grad():
    wav = model(**inputs, **kwargs).waveform[0].cpu().numpy()
sf.write(args.out, wav, model.config.sampling_rate)
print(f"{args.out}: {len(wav) / model.config.sampling_rate:.1f} s  ({text})")
