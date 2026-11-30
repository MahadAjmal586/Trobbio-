"""Urdu TTS benchmark on GPU, same protocol as english tts/benchmark.

For every corpus item, each model synthesizes two inputs:
  raw    - the text exactly as a system would emit it (4,582 روپے, 12.5%, 15/03/2026, ATM ...)
  spoken - a hand-normalized reading (چار ہزار پانچ سو بیاسی روپے ...)
so we can separate "can the model read digits/symbols itself" from "voice quality given clean text".

Text is synthesized sentence by sentence (the realistic streaming pattern), so
ttfa_s = time until the first sentence's audio is ready and gen_s = total time.

Backends (each needs its own venv because their transformers/torch pins conflict):
  mms    - transformers VitsModel          -> "../../english tts/.venv"
  coqui  - Coqui TTS VITS                  -> .venv-coqui
  parler - parler_tts (Indic-Parler-TTS)   -> .venv-parler
Models trained on Devanagari-script Urdu read the corpus's *_deva fields.

Character-level tokenizers silently discard characters outside their vocab (Latin letters, %, /,
digits for some models). Every record lists what was dropped so the report can show what never got spoken.

Results are appended to results/tts_runs.jsonl; re-running skips finished entries.

Usage:
    HF_HUB_OFFLINE=1 <venv>/bin/python run_tts_bench.py --models mms_original,mms_hamza --repeats 3
"""

import argparse
import gc
import json
import re
import resource
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).parent
CORPUS = HERE / "corpus.json"
AUDIO_DIR = HERE / "audio"
RESULTS = HERE / "results" / "tts_runs.jsonl"
MODES = ["raw", "spoken"]
# name -> (backend, HF repo, script of the training text)
MODELS = {
    "mms_original": ("mms", "facebook/mms-tts-urd-script_arabic", "arabic"),
    "mms_hamza": ("mms", "hamza-amin/mms-tts-urd-fine-tuned", "arabic"),
    "mms_zia": ("mms", "muhammadsaadgondal/mms-tts-urdu-finetune-zia-saab", "arabic"),
    "mms_sharjeel": ("mms", "sharjeel103/mms-tts-urdu-finetune", "arabic"),
    "vits_openbible": ("coqui", "multilingual-tts/VITS-OpenBible-Urdu", "devanagari"),
    "indic_parler": ("parler", "ai4bharat/indic-parler-tts", "arabic"),
}
PARLER_DESCRIPTION = ("A female speaker delivers a clear, moderately paced speech with a neutral tone. "
                      "The recording is of very high quality, with the speaker's voice sounding clear and very close up.")
SENTENCE_SPLIT = re.compile(r"(?<=[۔؟!?.])\s+")
PUNCT = set("۔،؟!?.,;:")  # dropped too, but only costs pauses, not words


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_SPLIT.split(text.strip()) if s]


def done_keys() -> set[tuple]:
    if not RESULTS.exists():
        return set()
    with RESULTS.open() as f:
        return {(r["model"], r["mode"], r["id"], r["rep"]) for r in map(json.loads, f)}


class MMS:
    def __init__(self, repo, device):
        from transformers import VitsModel, VitsTokenizer
        # tokenizer from THIS repo: fine-tunes can resize the character vocab
        self.tok = VitsTokenizer.from_pretrained(repo, local_files_only=True)
        self.model = VitsModel.from_pretrained(repo, local_files_only=True).to(device).eval()
        self.vocab = set(self.tok.get_vocab())
        self.sr = self.model.config.sampling_rate
        self.device = device

    def __call__(self, text):
        ids = self.tok(text, return_tensors="pt").to(self.device)
        if ids.input_ids.shape[-1] <= 2:  # tokenized to nothing
            return np.zeros(0, dtype=np.float32)
        with torch.inference_mode():
            return self.model(**ids).waveform[0].float().cpu().numpy()


class Coqui:
    def __init__(self, repo, device):
        from huggingface_hub import hf_hub_download
        from TTS.tts.utils.speakers import SpeakerManager
        from TTS.utils.synthesizer import Synthesizer
        files = {f: hf_hub_download(repo, f) for f in ("model_last.pth", "config.json", "speakers.pth")}
        self.synth = Synthesizer(tts_checkpoint=files["model_last.pth"], tts_config_path=files["config.json"],
                                 tts_speakers_file=files["speakers.pth"], use_cuda=device == "cuda")
        model = self.synth.tts_model
        if model.speaker_manager is None:  # Synthesizer does not always wire the speakers file in
            model.speaker_manager = SpeakerManager(speaker_id_file_path=files["speakers.pth"])
        self.speaker = sorted(model.speaker_manager.speaker_names)[0]
        chars = self.synth.tts_config.characters
        self.vocab = set(chars.characters) | set(chars.punctuations)
        self.sr = self.synth.output_sample_rate

    def __call__(self, text):
        if not any(c in self.vocab and not c.isspace() for c in text):
            return np.zeros(0, dtype=np.float32)
        with torch.inference_mode():
            wav = self.synth.tts(text=text, speaker_name=self.speaker, split_sentences=False)
        return np.asarray(wav, dtype=np.float32)


class Parler:
    def __init__(self, repo, device):
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(
            repo, torch_dtype=torch.float16).to(device).eval()
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.desc_tok = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.desc = self.desc_tok(PARLER_DESCRIPTION, return_tensors="pt").to(device)
        self.vocab = None  # subword tokenizer: nothing is silently dropped
        self.sr = self.model.config.sampling_rate
        self.device = device

    def __call__(self, text):
        prompt = self.tok(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            wav = self.model.generate(input_ids=self.desc.input_ids, attention_mask=self.desc.attention_mask,
                                      prompt_input_ids=prompt.input_ids,
                                      prompt_attention_mask=prompt.attention_mask)
        return wav[0].float().cpu().numpy()


BACKENDS = {"mms": MMS, "coqui": Coqui, "parler": Parler}


def dropped(vocab, text: str) -> list[str]:
    if vocab is None:
        return []
    return sorted({c for c in text if c not in vocab and not c.isspace()})


def timed_synth(synth, text):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    parts, ttfa = [], None
    for sent in sentences(text):
        wav = synth(sent)
        torch.cuda.synchronize()
        if ttfa is None:
            ttfa = time.perf_counter() - t0
        parts.append(wav)
    gen_s = time.perf_counter() - t0
    return np.concatenate(parts), ttfa, gen_s


def bench_model(name, corpus, repeats, device, done, out):
    backend, repo, script = MODELS[name]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    synth = BACKENDS[backend](repo, device)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    sr = synth.sr

    torch.manual_seed(0)
    t0 = time.perf_counter()
    synth("सलाम." if script == "devanagari" else "سلام")
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - t0
    out.write(json.dumps({"model": name, "mode": "_meta", "id": "_load", "rep": 0, "backend": backend,
                          "repo": repo, "script": script,
                          "load_s": load_s, "cold_first_call_s": cold_s}) + "\n")
    out.flush()
    print(f"[{name}] load {load_s:.1f}s, cold first call {cold_s:.2f}s", flush=True)

    for mode in MODES:
        for rep in range(repeats):
            for item in corpus:
                key = (name, mode, item["id"], rep)
                if key in done:
                    continue
                field = "text" if mode == "raw" else "spoken"
                text = item[field + "_deva"] if script == "devanagari" else item[field]
                text = unicodedata.normalize("NFD", text) if script == "devanagari" else text
                torch.manual_seed(1000 * rep + 7)
                wav, ttfa, gen_s = timed_synth(synth, text)
                path = AUDIO_DIR / name / mode / f"{item['id']}_r{rep}.wav"
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, wav, sr)
                audio_s = len(wav) / sr
                gone = dropped(synth.vocab, text)
                rec = {
                    "model": name, "mode": mode, "id": item["id"], "rep": rep,
                    "category": item["category"], "chars": len(text),
                    "n_sentences": len(sentences(text)),
                    "gen_s": gen_s, "ttfa_s": ttfa, "audio_s": audio_s,
                    "rtf": gen_s / audio_s if audio_s else None,
                    "dropped_chars": gone,
                    "dropped_content": [c for c in gone if c not in PUNCT],
                    "digits_in_input": sum(c.isdigit() for c in text),
                    "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
                    "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                    "sr": sr, "wav": str(path.relative_to(HERE)),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{name}/{mode}/r{rep}] {item['id']}: gen {gen_s:.3f}s "
                      f"ttfa {ttfa:.3f}s audio {audio_s:.2f}s RTF {rec['rtf'] or 0:.3f} "
                      f"dropped {''.join(rec['dropped_content'])}", flush=True)

    del synth
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="all", help="comma list or 'all'")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()

    if not torch.cuda.is_available():
        sys.exit("CUDA not available - refusing to benchmark on CPU")
    device = "cuda"
    names = list(MODELS) if args.models == "all" else args.models.split(",")
    corpus = json.loads(CORPUS.read_text())
    RESULTS.parent.mkdir(exist_ok=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | items: {len(corpus)} | repeats: {args.repeats}")

    done = done_keys()
    with RESULTS.open("a") as out:
        for name in names:
            try:
                bench_model(name, corpus, args.repeats, device, done, out)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[{name}] CUDA out of memory - skipped", flush=True)


if __name__ == "__main__":
    main()
