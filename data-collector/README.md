# Data collector: Urdu speech with human subtitles

Collects training clips for Urdu TTS from YouTube videos that have an **uploaded (human) Urdu subtitle track**. The
subtitle is the text; the audio is cut along the subtitle lines into 15–20 s clips and checked before it is kept:

| Check | How | Rejected as |
|---|---|---|
| Human subtitles | madda use, punctuation, Urdu script (`numbers_ur.classify_track`); auto-captions are never used | `rejected_subtitles` |
| One voice per clip | no clip spans a new speaker's line (podcasts) | `speaker_change` |
| Clear voice | Demucs voice-to-background ratio ≥ 20 dB, no clipping | `background_noise_or_music`, `clipped_audio` |
| Speech matches text | Whisper (checker only, never the source of text) similarity ≥ 0.60, else review | `speech_does_not_match_text` |
| Numbers (when present) | a number in the text must also be heard | `number_not_confirmed` (review) |

Output per dataset folder: `wavs/` (24 kHz mono), `review/`, `metadata.csv` (`id|text|text`), `manifest.jsonl`
(text, numbers, source video and channel, scores). Everything is resumable: progress lives in `state/<dataset>.db`.

## Runs

| | Script | What |
|---|---|---|
| Podcasts | `collect_podcasts.sh a\|b` (systemd `voice-podcast@a/b`) | Urdu podcasts, numbers optional, 10 h per worker, 2 workers per GPU |
| Number speech | `collect_forever_lab.sh` | datasets with spoken numbers (`config/profiles/dataset*.yaml`) |
| One run | `run_lab.sh MINUTES PROFILE` | `collect.py --profile PROFILE run`, then export and status |

```bash
.venv/bin/python collect.py --profile podcast_mahad-1_a status   # progress and rejection reasons
.venv/bin/python -m pytest -q tests                              # unit tests (no GPU, no network)
```

## Several workers, several PCs

- Each worker has its own profile (`config/profiles/podcast_<PC>_<a|b>.yaml`): its own database, dataset folder and
  every 4th line of `config/queries_podcast.txt` (`shards`/`shard`), so no two workers run the same search.
- Workers skip videos and text another worker already has: `state/*.db` on the same PC, and `shared_state/*.db`,
  copies each worker publishes every 10 min (`share_state: true`) and Syncthing carries to the other PC.
- Sources: every search and every channel of a productive video is tried once; after that the best clips-per-video
  goes first.
- GPU: `gpu_memory_limit_gb` is a whole-card budget; `gpu_process_limit_gb` caps one worker (for a card shared with
  the document assistant).
- Stopping is clean (`systemctl stop voice-podcast@a`): the collector saves its progress; a killed run redoes only
  the video it was on.

Exit codes of `collect.py run`: 0 time limit, 3 YouTube refused (the loop waits 2 h and never tries to get around
it), 4 a source could not be listed, 6 every source used up, 7 target or disk cap reached.

The collector only downloads what YouTube serves publicly, waits between requests (`config/collector.conf`), and
keeps no source audio: only the checked clips. Respect the rights of the channels when you use the data.
