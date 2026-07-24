# Setup notes — desktop_app.py

Reproduces the working environment for the hands-free EN⇄ES translator.
Verified 2026-07-09 on Windows 11, Python 3.11.8 (CPU torch).

## 1. Python packages

```powershell
pip install -r requirements.txt
```

## 2. ffmpeg (system binary, required by Whisper)

Not a pip package — install the system tool and reopen your terminal:

```powershell
winget install --id Gyan.FFmpeg -e
```

Verify in a **new** terminal: `ffmpeg -version`

## 3. Run

```powershell
python desktop_app.py
```

Speak clearly in English or Spanish. First launch takes ~30–60s to load
models (status bar: "Booting Models…" → "Ready!").

## Model files (in Assignment1_mBART/ and saved_lora_adapter/)

Loading priority (best first):
1. `Assignment1_mBART/mbart_en_es_finetuned.pt` — fine-tuned mBART, BLEU 40.79 ✅ present
2. `saved_lora_adapter/` — LoRA adapter fallback
3. base `facebook/mbart-large-50-many-to-many-mmt` — final fallback

`Assignment1_mBART/rag_index.pkl` — optional exact-match dictionary shortcut.

## Gotchas that were fixed (why the pins matter)

| Problem | Symptom | Fix |
|---|---|---|
| numpy 2.x vs torch 2.3.0 | `Failed to initialize NumPy: _ARRAY_API not found`; Whisper breaks | pin `numpy==1.26.4` |
| peft 0.19.1 adapter vs old transformers | `ImportError: cannot import name 'EncoderDecoderCache'` / `unexpected keyword argument 'alora_invocation_tokens'` | keep `transformers==4.46.3` **with** `peft==0.19.1` |
| ffmpeg missing | Whisper fails to decode audio | `winget install Gyan.FFmpeg` |
| pyaudio missing | `sr.Microphone()` fails | `pip install pyaudio` (wheels exist for py3.11) |

The mBART base model (~2.3 GB) and Whisper "small" (~460 MB) download
automatically on first run and are cached under `~/.cache/huggingface`
and `~/.cache/whisper`.
