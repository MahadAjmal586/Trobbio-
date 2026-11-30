"""Speak the 3 test sentences with a run's best_model (CPU only, training keeps the GPU)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import soundfile as sf, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transformers import VitsModel, VitsTokenizer
from urdu_text import for_synthesis
from sample_latest_tests import tests
run, speaker = sys.argv[1], (int(sys.argv[2]) if len(sys.argv) > 2 else None)
best = HERE / "work" / "runs" / run / "best_model"
ckpt = (best / "CHECKPOINT").read_text().split()[0].strip()
model = VitsModel.from_pretrained(best).eval(); tok = VitsTokenizer.from_pretrained(best)
out = HERE / "work" / "runs" / run / "samples" / "best"; out.mkdir(parents=True, exist_ok=True)
kw = {"speaker_id": speaker} if speaker is not None and model.config.num_speakers > 1 else {}
for i, t in enumerate(tests, 1):
    torch.manual_seed(0)
    with torch.no_grad():
        wav = model(**tok(for_synthesis(t), return_tensors="pt"), **kw).waveform[0].numpy()
    f = out / f"{run}_best_{ckpt}_test{i}.wav"; sf.write(f, wav, model.config.sampling_rate)
    print(f"{f.name}: {len(wav)/model.config.sampling_rate:.1f} s")
