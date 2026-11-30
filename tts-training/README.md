# Urdu TTS fine-tuning (MMS-VITS)

Fine-tunes **facebook/mms-tts-urd-script_arabic** (VITS, 16 kHz, 36 M parameters) on the voice collector's
accepted clips. Nothing is trained from scratch: the MMS Urdu generator is the starting point and its original
discriminator (`D_100000.pth`, published by Meta) is restored, so the GAN continues from where MMS stopped.

| PC | Run | Data | Model |
|---|---|---|---|
| **mahad-1** (RTX A4000 16 GB, free) | `all30h` | all ~30 h, 45 channels | multi-speaker: every voice gets its own speaker id |
| **shehzada-lab** (RTX A4000, shared, ~6 GB free) | `sunojano` | Dekho Suno Jano only, ~12.5 h | single speaker: the main narrator only |

## Steps (same on both PCs, run inside `tts-training/`)

```bash
./setup_env.sh                                   # once: environment, training code, base model + discriminator
.venv/bin/python prepare_data.py --name all30h                                             # mahad-1
.venv/bin/python prepare_data.py --name sunojano --channel "Dekho Suno Jano" --single-speaker   # shehzada-lab
./train.sh configs/mahad1_all30h.json check      # 30 steps: does it run, how much GPU memory
./train.sh configs/mahad1_all30h.json            # the real run (background, resumable)
.venv/bin/python evaluate.py --run all30h --watch   # scores every checkpoint, keeps the best in best_model/
.venv/bin/python synthesize.py --run all30h --speaker 0 --text "آج درجہ حرارت 25 ڈگری ہے" --out test.wav
```
(on shehzada-lab: `configs/shehzada_sunojano.json` and `--run sunojano`)

Progress: `tail -f work/runs/<run>.log`, TensorBoard `.venv/bin/tensorboard --logdir work/runs/<run>`,
results `work/runs/<run>/eval_results.md`, best model + example audio `work/runs/<run>/best_model/`.
Stopping is safe (`pkill -f run_vits_finetuning.py`): `./train.sh` continues from the newest checkpoint.

## What makes it good (and why)

**Data (prepare_data.py)** — the biggest lever for TTS quality.
- **Numbers spoken exactly as heard.** Nearly every clip has digits. Each numeral gets every common reading
  ("1990" → انیس سو نوے / ایک ہزار نو سو نوے, "2.5" → ڈھائی / دو اعشاریہ پانچ, "1500" → ڈیڑھ ہزار …) and the one
  that matches Whisper's transcript of that very clip is used; clips where none matches are dropped.
- **Text in the model's own alphabet.** MMS Urdu knows 58 characters and no punctuation; honorific signs
  (ﷺ ؓ ؑ …) are written out, Arabic letter variants mapped, diacritics removed, clips with Latin letters dropped.
- **Background music removed** with Demucs vocal separation (Dekho Suno Jano's median voice-to-background ratio
  is 25 dB, i.e. clearly audible music); then silence trimmed, loudness normalised to -20 LUFS, 16 kHz mono.
- **One voice per speaker id.** ECAPA speaker embeddings are clustered: for Suno Jano only the main narrator's
  cluster is kept (guests, ads, co-hosts removed); for the 30 h set every voice with ≥ 10 min becomes its own
  speaker, so the model learns separate voices instead of an average of 45 channels.
- **Misaligned subtitles removed**: clips whose speaking rate (characters/second) is more than 3 MADs from that
  speaker's median, i.e. the subtitle has missing or extra words.

**Training (finetune-hf-vits recipe for MMS, configs/)**
- Full VITS GAN fine-tuning (generator + discriminator, mel/KL/duration/feature-matching losses with the weights
  recommended for MMS: mel 35, KL 1.5, disc 3), learning rate 2e-5, AdamW β = (0.8, 0.99), fp16.
- Multi-speaker run: new speaker-embedding table on top of the MMS weights (`override_speaker_embeddings`).
- Long runs (60 k / 40 k steps) with a checkpoint every 2–2.5 k steps; resumable.

**Choosing the model (evaluate.py)** — GAN losses do not tell you which checkpoint sounds best, so each
checkpoint reads the held-out sentences aloud and is scored by Whisper CER (intelligibility) and ECAPA similarity
to the real speaker (voice match); the base MMS model is scored too, as the reference.

## Files

| File | |
|---|---|
| `urdu_text.py` | text cleaning, number verbalisation |
| `prepare_data.py` | clips → cleaned 16 kHz training set (`work/data/<run>/`, with `report.md`) |
| `setup_env.sh`, `patch_vendor.py` | environment, finetune-hf-vits (pinned commit 6f3f51f) + 2 fixes |
| `configs/*.json` | hyper-parameters per PC |
| `train.sh` | start / resume / memory check |
| `evaluate.py`, `synthesize.py` | checkpoint scoring + best model export, text → speech |
| `work/` | data, base model, runs — per PC, **not synced** |

Licence: MMS weights are CC BY-NC 4.0, so the fine-tuned models are non-commercial too. The voices are real
YouTube narrators: check consent / permitted use with your supervisor before publishing a cloned voice.
