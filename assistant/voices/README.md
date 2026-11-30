# Voices

The voice service (`../voice_server.py`) loads two fine-tuned Urdu voices from this folder:

| Folder | Voice | Hugging Face |
|---|---|---|
| `sunojano/` | Suno Jano: one speaker, ~12.5 h (checkpoint-34000) | `mms-tts-urdu-suno-jano` |
| `all30h/` | All voices: 25 speakers, ~30 h (checkpoint-60000), with `speakers.json` | `mms-tts-urdu-all-voices` |

Fetch them with `scripts/download_voices.sh` (weights are not stored in git).
