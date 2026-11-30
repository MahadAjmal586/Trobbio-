"""Speak the same 3 test sentences with Meta's original MMS Urdu model (CPU)."""
import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import soundfile as sf, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transformers import VitsModel, VitsTokenizer
from urdu_text import for_synthesis
from sample_latest_tests import tests
name = "facebook/mms-tts-urd-script_arabic"
model = VitsModel.from_pretrained(name).eval(); tok = VitsTokenizer.from_pretrained(name)
out = HERE / "work" / "samples_mms_base"; out.mkdir(parents=True, exist_ok=True)
for i, t in enumerate(tests, 1):
    torch.manual_seed(0)
    with torch.no_grad():
        wav = model(**tok(for_synthesis(t), return_tensors="pt")).waveform[0].numpy()
    f = out / f"mms_base_test{i}.wav"; sf.write(f, wav, model.config.sampling_rate)
    print(f"{f.name}: {len(wav)/model.config.sampling_rate:.1f} s")
