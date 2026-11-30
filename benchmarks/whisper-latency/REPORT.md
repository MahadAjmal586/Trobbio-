# Whisper + TTS timing — 26 Nov 2026, 12:39 PM

STT: faster-whisper `large-v3-turbo` on **cuda** (int8_float16, beam 5), loaded in 3.5 s.  
TTS English: `kokoro` on **cuda**, loaded in 6.0 s, peak VRAM 664 MB.  
TTS Urdu: `mms` on **cuda**, loaded in 2.6 s, peak VRAM 252 MB.  

Times are medians of repeated runs, after a warm-up call; model loading is a one-off cost and is not included. RTF = processing time / audio length (below 1 = faster than real time).

## Summary: time from the user to the reply (no LLM in between)

| Language | Setting | Speech → text ready | Text → first reply audio | Total |
|---|---|---:|---:|---:|
| English | whole sentence | 525 ms | 183 ms | **708 ms** |
| English | word by word | 2511 ms | 110 ms | **2621 ms** |
| Urdu | whole sentence | 591 ms | 145 ms | **736 ms** |
| Urdu | word by word | 2766 ms | 94 ms | **2860 ms** |

- *Speech → text ready*: whole sentence = transcribe once after the user stops talking; word by word = how far the live transcript is behind when the user stops (it has to catch up first).
- *Text → first reply audio*: whole sentence = synthesize the full sentence; word by word = synthesize the first word alone.

## Text to speech — English (kokoro)

| # | Words | Audio | Whole sentence | RTF | Word by word: avg / slowest word | Word by word: all words |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 1.95 s | 168 ms | 0.086 | 121 ms / 131 ms | 603 ms |
| 2 | 9 | 2.70 s | 161 ms | 0.060 | 112 ms / 136 ms | 1007 ms |
| 3 | 11 | 4.12 s | 183 ms | 0.044 | 121 ms / 168 ms | 1331 ms |
| 4 | 14 | 5.72 s | 232 ms | 0.040 | 112 ms / 141 ms | 1569 ms |
| 5 | 19 | 5.85 s | 229 ms | 0.039 | 106 ms / 133 ms | 2018 ms |

Listen: `audio/en_N.wav` (whole sentence) vs `audio/en_N_words.wav` (word by word).

## Text to speech — Urdu (mms)

| # | Words | Audio | Whole sentence | RTF | Word by word: avg / slowest word | Word by word: all words |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 2.94 s | 170 ms | 0.058 | 109 ms / 122 ms | 544 ms |
| 2 | 8 | 3.14 s | 131 ms | 0.042 | 104 ms / 122 ms | 834 ms |
| 3 | 12 | 4.27 s | 145 ms | 0.034 | 54 ms / 102 ms | 652 ms |
| 4 | 15 | 7.94 s | 115 ms | 0.014 | 92 ms / 125 ms | 1379 ms |
| 5 | 19 | 6.80 s | 171 ms | 0.025 | 82 ms / 102 ms | 1562 ms |

Characters the model ignored: ، ؟ ۔

Listen: `audio/ur_N.wav` (whole sentence) vs `audio/ur_N_words.wav` (word by word).

## Speech to text — English

| Audio | Source | Whole sentence | RTF | Word errors | Word by word: avg call | Behind at end | Most behind |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1.95 s | kokoro (synthetic) | 484 ms | 0.248 | 0% | 457 ms | 1547 ms | 1547 ms |
| 2.70 s | kokoro (synthetic) | 468 ms | 0.173 | 0% | 451 ms | 2455 ms | 2455 ms |
| 4.12 s | kokoro (synthetic) | 534 ms | 0.130 | 8% | 478 ms | 2511 ms | 2511 ms |
| 5.72 s | kokoro (synthetic) | 527 ms | 0.092 | 0% | 490 ms | 2643 ms | 2643 ms |
| 5.85 s | kokoro (synthetic) | 525 ms | 0.090 | 0% | 514 ms | 4923 ms | 4923 ms |

| Said | Whisper heard (whole sentence) |
|---|---|
| Hello, how are you today? | Hello, how are you today? |
| Please turn off the lights in the living room. | Please turn off the lights in the living room. |
| The meeting has been moved to Thursday afternoon at three o'clock. | The meeting has been moved to Thursday afternoon at 3 o'clock. |
| Our final year project is a voice assistant that understands both English and Urdu. | Our final year project is a voice assistant that understands both English and Urdu. |
| If the weather stays clear tomorrow, we will leave early in the morning and reach the city before lunch. | If the weather stays clear tomorrow, we will leave early in the morning and reach the city before lunch. |

## Speech to text — Urdu

| Audio | Source | Whole sentence | RTF | Word errors | Word by word: avg call | Behind at end | Most behind |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2.94 s | mms (synthetic) | 521 ms | 0.177 | 0% | 460 ms | 822 ms | 822 ms |
| 3.14 s | mms (synthetic) | 532 ms | 0.170 | 25% | 502 ms | 1915 ms | 1915 ms |
| 4.27 s | mms (synthetic) | 591 ms | 0.138 | 0% | 529 ms | 2766 ms | 2766 ms |
| 7.94 s | mms (synthetic) | 714 ms | 0.090 | 40% | 606 ms | 3009 ms | 3009 ms |
| 6.80 s | mms (synthetic) | 745 ms | 0.110 | 5% | 590 ms | 5087 ms | 5087 ms |
| 15.09 s | voice collector (real speech) | 1099 ms | 0.073 | 20% | 742 ms | 18076 ms | 18076 ms |
| 15.20 s | voice collector (real speech) | 989 ms | 0.065 | 26% | 744 ms | 14196 ms | 14196 ms |

| Said | Whisper heard (whole sentence) |
|---|---|
| السلام علیکم، آپ کیسے ہیں؟ | السلام علیکم آپ کیسے ہیں |
| براہ کرم کمرے کی بتیاں بند کر دیں۔ | برا کرم کمرے کی بتیاں بین کر دیں |
| آج موسم بہت اچھا ہے اور ہم شام کو باہر جائیں گے۔ | آج موسم بہت اچھا ہے اور ہم شام کو باہر جائیں گے |
| میرا فائنل ایئر پروجیکٹ ایک وائس اسسٹنٹ ہے جو اردو اور انگریزی دونوں سمجھتا ہے۔ | میہ فائنل ایئر پرو جیکٹ ایک وائس اسو سٹینٹ ہے جو اردو اور انیریزی دونوں سمجھتا ہے |
| اگر کل موسم صاف رہا تو ہم صبح سویرے نکلیں گے اور دوپہر سے پہلے شہر پہنچ جائیں گے۔ | اگر کل موسن صاف رہا تو ہم صبح سویرے نکلیں گے اور دوپہر سے پہلے شہر پہنچ جائیں گے |
| دیکھتے ہیں آپ ان 12 اسلامک سوالوں میں سے کتنے صحیح جواب دیتے ہیں؟ ہر سوال کو دھیان سے سنئیے کیونکہ کچھ سوال آسان لگ کر ب | دیکھتے ہیں آپ ان بارہ اسلامی سوالوں میں سے کتنے صحیح جواب دیتے ہیں ہر سوال کو زیان سے سنیے کیونکہ کچھ سوال آسان لگ کر بھ |
| اور ساٹھ فیصد نوجوان موٹاپے یا شوگر کا شکار ہیں۔ لیکن ایک مقابلہ چل رہا ہے۔ دیکھتے رہیے۔ پچیس سال بعد، یعنی 2050 تک، مشر | اور ساٹھ فیصد نوجوان موٹاپے یا شوگر کا شکار ہیں لیکن ایک مقابلہ چل رہا ہے دیکھتے رہیے پچیس سال بعد یعنی دو ہزار پچاس تک  |

