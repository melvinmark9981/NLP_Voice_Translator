# 🎙️ Bidirectional Voice-to-Voice AI Translator (EN ↔ ES)

An end-to-end Natural Language Processing pipeline for real-time, **bidirectional** voice
translation between English and Spanish. The system listens hands-free, automatically
detects which language is being spoken, translates it, and speaks the reply out loud.

## 🚀 Features

* **Neural Machine Translation:** `facebook/mbart-large-50-many-to-many-mmt`, fine-tuned
  with a **LoRA adapter on 38k conversational EN–ES pairs** (OPUS-100).
* **Autonomous EN ↔ ES detection:** Whisper transcribes speech and detects the language,
  then the pipeline automatically routes the translation to the *other* language — no
  buttons, no language selection.
* **Hands-free desktop app:** A multi-threaded Tkinter app with Voice Activity Detection
  (VAD) that listens, detects silence, translates, and speaks entirely on its own.
* **RAG dictionary shortcut:** An exact-match lookup layer for common phrases.
* **Output polish:** Capitalization, punctuation, and Spanish inverted `¿`/`¡` applied to
  the translated text and speech.

## 📊 Results (BLEU on held-out test set)

| Model | BLEU |
|---|---|
| LoRA fine-tune (standard) | **27.81** |
| LoRA fine-tune (enhanced) | **28.44** |

The enhanced adapter is shipped in `Assignment1_mBART/lora_adapter_38k/`.

## 🛠️ Technology Stack

* **Language:** Python 3.11 (CPU-friendly; no GPU required)
* **ASR (Speech-to-Text):** OpenAI Whisper (`small`)
* **NMT (Translation):** mBART-50 + LoRA adapter (PEFT)
* **TTS (Text-to-Speech):** Edge-TTS (neural voices)
* **Audio / UI:** Tkinter, SpeechRecognition, PyAudio, Pygame

## ⚙️ Installation

**1. Install Python dependencies:**
```bash
pip install -r requirements.txt
```

**2. Install FFmpeg (system binary, required by Whisper):**
```bash
# Windows
winget install --id Gyan.FFmpeg -e
```
Reopen your terminal afterwards so FFmpeg is on `PATH`. See `SETUP.md` for full details
and the version pins that matter.

## ▶️ How to Run

```bash
python desktop_app.py
```

Wait for the status bar to reach **"Ready!"**, then just speak in English or Spanish.
The app auto-detects silence, translates, and replies out loud. Two buttons at the bottom
let you test the fine-tuned model and the LoRA adapter on a sample sentence.

> First launch downloads the base mBART model (~2.3 GB) and Whisper `small` (~460 MB),
> which are then cached locally.

## 📓 Reproducing the model

`Assignment1_Complete.ipynb` reproduces everything **from scratch** — it downloads
OPUS-100 (`Helsinki-NLP/opus-100`, en-es), builds the train/dev/test splits, trains the
LoRA adapter, evaluates it, and exports the adapter + artifacts. No pre-existing data
files are required.

## 📂 Key files

| Path | Description |
|---|---|
| `desktop_app.py` | Hands-free autonomous translator (main app) |
| `app_ui.py` | Optional push-to-talk interface |
| `Assignment1_Complete.ipynb` | Training + evaluation notebook (reproducible) |
| `Assignment1_mBART/lora_adapter_38k/` | The fine-tuned LoRA adapter (BLEU 28.44) |
| `Assignment1_mBART/mbart_lora_finetuned.pt` | Merged full-weight model used by the app |
| `requirements.txt` / `SETUP.md` | Dependencies and environment setup |
