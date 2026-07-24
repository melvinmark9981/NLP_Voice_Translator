# 🎙️ Bidirectional Voice-to-Voice AI Translator (EN ⇄ ES)

A real-time, **hands-free speech-to-speech** translation system between English and
Spanish. It listens, automatically detects the spoken language, translates in the correct
direction with a **LoRA-fine-tuned mBART-50** model, and speaks the reply aloud — no
buttons, no manual language selection.

---

## 🧩 Pipeline

Speech flows through an ASR → translate → speak pipeline with two reliability layers:

| Stage | Component | Role |
|---|---|---|
| 1 | **Whisper (small)** | Speech-to-text + language identification |
| 2 | **Language router** | Detects EN vs ES and sets the translation direction |
| 3 | **RAG dictionary** | Exact-match lookup for common phrases (correct accents / idioms) |
| 4 | **mBART-50 + LoRA** | Neural translation when no dictionary match applies |
| 5 | **Output polish** | Capitalization, punctuation, Spanish `¿` / `¡` |
| 6 | **Neural TTS** | Speaks the translation (Edge-TTS) |

Two front-ends share this pipeline: a hands-free **Tkinter desktop app** (with voice-activity
detection) and a browser-based **Gradio** push-to-talk app.

---

## 📊 Results

Evaluated **EN→ES on 30 held-out OPUS-100 test sentences** (seed = 42, beam search),
scored with sacreBLEU, rouge-score, NLTK METEOR, and jiwer.

| Metric | Standard LoRA | Enhanced (RAG) |
|---|---|---|
| **BLEU** | **27.81** | **28.44** |
| chrF | 48.98 | 49.94 |
| ROUGE-L | 0.543 | 0.562 |
| METEOR | 0.443 | 0.447 |
| WER (lower is better) | 0.642 | 0.629 |

**Fine-tuning lifts BLEU by ~7 points over the untouched base model**, measured with
identical code on the same test set:

| Model | BLEU |
|---|---|
| Base mBART-50 (no fine-tuning) | 20.73 |
| **LoRA fine-tuned (this project)** | **27.81** |

> A *dictionary-style* BLEU of 51.12 can be measured on the curated phrase set, but it is
> **not** comparable to the corpus scores above: those phrases appear in training and are
> retrievable via RAG, so that figure reflects data leakage and is reported for
> transparency only. The honest, held-out result is **BLEU 27.81 / 28.44**.

---

## 🧠 Model & Fine-Tuning

- **Base model:** `facebook/mbart-large-50-many-to-many-mmt` (610M parameters).
- **Method:** Low-Rank Adaptation (LoRA) — `r=8`, `α=16`, on `q_proj` / `v_proj`.
  Only **1.18M parameters (0.19%)** are trained; the base model stays frozen (4.6 MB adapter).
- **Data:** OPUS-100 (en-es) + a curated accented dictionary → **38,252 pairs** after
  filtering, split 80/10/10 (**30,601** train).
- **Training:** 3 epochs; loss 1.57 → 1.47 → 1.40.

---

## 🛠️ Tech Stack

Python 3.11 (CPU-friendly) · OpenAI Whisper · mBART-50 + PEFT/LoRA · Edge-TTS ·
Tkinter / Gradio · SpeechRecognition, PyAudio, Pygame.

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

Whisper also needs the **FFmpeg** system binary:

```bash
# Windows
winget install --id Gyan.FFmpeg -e
```

Reopen your terminal so FFmpeg is on `PATH`. See `SETUP.md` for the exact version pins
that matter (e.g. `numpy<2`, matched `transformers`/`peft`).

## ▶️ Run

```bash
python desktop_app.py       # hands-free desktop app
# or
python app_ui.py            # Gradio push-to-talk UI
```

Wait for **"Ready!"**, then speak in English or Spanish. First launch downloads the base
mBART model (~2.3 GB) and Whisper `small` (~460 MB), cached locally afterward.

---

## 📓 Reproducibility

`Assignment1_Complete.ipynb` rebuilds everything **from scratch** — downloads OPUS-100,
constructs the train/dev/test splits, trains the LoRA adapter, evaluates it, and exports
the adapter + artifacts. No pre-existing data files required.

## 📂 Key Files

| Path | Description |
|---|---|
| `desktop_app.py` | Hands-free autonomous translator (main app) |
| `app_ui.py` | Gradio push-to-talk interface |
| `Assignment1_Complete.ipynb` | Training + evaluation notebook (reproducible) |
| `Assignment1_mBART/lora_adapter_38k/` | Fine-tuned LoRA adapter |
| `requirements.txt` / `SETUP.md` | Dependencies and environment setup |

---

## 📚 References

- Liu et al. (2020), *Multilingual Denoising Pre-training for NMT* (mBART).
- Tang et al. (2020), *Multilingual Translation with Extensible Multilingual Pretraining* (mBART-50).
- Hu et al. (2021), *LoRA: Low-Rank Adaptation of Large Language Models.*
- Radford et al. (2023), *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper).
- Zhang et al. (2020), *Improving Massively Multilingual NMT* (OPUS-100).
