"""Export the newest checkpoint of a run and speak 3 test sentences (CPU only, training keeps the GPU)."""
import os, re, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import soundfile as sf, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import export
from transformers import VitsModel, VitsTokenizer
from urdu_text import for_synthesis

run, speaker = sys.argv[1], (int(sys.argv[2]) if len(sys.argv) > 2 else None)
run_dir = HERE / "work" / "runs" / run
ckpt = max(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
out = run_dir / f"export-{ckpt.name}"
if not (out / "model.safetensors").exists():
    export(ckpt, run_dir, out)
model = VitsModel.from_pretrained(out).eval()
tok = VitsTokenizer.from_pretrained(out)
tests = [
    "السلام علیکم، آج موسم بہت خوشگوار ہے اور ہلکی ہلکی ہوا چل رہی ہے۔",
    "پاکستان کی آبادی تقریباً 24 کروڑ ہے اور اس کا رقبہ 796096 مربع کلومیٹر ہے۔",
    "کہا جاتا ہے کہ صدیوں پہلے اس پہاڑ کے دامن میں ایک پراسرار شہر آباد تھا، جس کے راز آج تک کوئی نہیں جان سکا۔",
]
samples = run_dir / "samples"; samples.mkdir(exist_ok=True)
kw = {"speaker_id": speaker} if speaker is not None and model.config.num_speakers > 1 else {}
for i, t in enumerate(tests, 1):
    torch.manual_seed(0)
    with torch.no_grad():
        wav = model(**tok(for_synthesis(t), return_tensors="pt"), **kw).waveform[0].numpy()
    f = samples / f"{run}_{ckpt.name}_test{i}.wav"
    sf.write(f, wav, model.config.sampling_rate)
    print(f"{f.name}: {len(wav)/model.config.sampling_rate:.1f} s")
print("MODEL", out)
