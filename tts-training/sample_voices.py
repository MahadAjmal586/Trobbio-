"""One long sentence (no numbers) in every voice of a run's best_model (CPU only)."""
import os, sys, json, re
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import soundfile as sf, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transformers import VitsModel, VitsTokenizer
from urdu_text import for_synthesis
TEXT = ("ایک چھوٹے سے گاؤں میں ایک محنتی کسان رہتا تھا جو ہر صبح سورج نکلنے سے پہلے اپنے کھیتوں کی طرف چل پڑتا، "
        "اور شام کو جب وہ تھکا ہارا گھر لوٹتا تو اس کے بچے خوشی سے اس کا استقبال کرتے اور سب مل کر کھانا کھاتے۔")
run = sys.argv[1]
best = HERE / "work" / "runs" / run / "best_model"
ckpt = (best / "CHECKPOINT").read_text().split()[0].strip()
model = VitsModel.from_pretrained(best).eval(); tok = VitsTokenizer.from_pretrained(best)
out = HERE / "work" / "runs" / run / "samples" / "all-diff voices"; out.mkdir(parents=True, exist_ok=True)
spk_file = HERE / "work" / "data" / run / "speakers.json"
speakers = json.loads(spk_file.read_text()) if model.config.num_speakers > 1 else {"Dekho Suno Jano (main narrator)": None}
inputs = tok(for_synthesis(TEXT), return_tensors="pt")
for name, sid in sorted(speakers.items(), key=lambda kv: (kv[1] is None, kv[1])):
    torch.manual_seed(0)
    kw = {} if sid is None else {"speaker_id": sid}
    with torch.no_grad():
        wav = model(**inputs, **kw).waveform[0].numpy()
    safe = re.sub(r"[^\w\- ]+", "", name).strip().replace(" ", "_")
    f = out / (f"{run}_{ckpt}_" + (f"spk{sid:02d}_{safe}" if sid is not None else safe) + ".wav")
    sf.write(f, wav, model.config.sampling_rate)
    print(f"{f.name}: {len(wav)/model.config.sampling_rate:.1f} s")
