"""
============================================================
 Hands-Free Autonomous Translator  (EN <-> ES)
============================================================
 Autonomous voice interface (Tkinter + VAD auto-listening + Edge-TTS)
       +
 Fine-tuned mBART-50 (38k pairs)
       +
 RAG exact-match shortcut (optional, if rag_index.pkl present)

 FOLDER SETUP (put these next to this file):
   desktop_app.py                           <- this file
   Assignment1_mBART/
       mbart_en_es_finetuned.pt             <- fine-tuned weights (optional but recommended)
       rag_index.pkl                        <- RAG index (optional)
   Assignment1_mBART/lora_adapter_38k/      <- LoRA adapter (optional fallback)

 MODEL LOADING PRIORITY:
   1. Fine-tuned .pt weights            (best quality)
   2. LoRA adapter                      (fallback)
   3. Base pretrained mBART-50          (final fallback)

 RUN:
   pip install torch transformers sentencepiece openai-whisper
   pip install edge-tts SpeechRecognition pygame peft pyaudio
   python desktop_app.py
============================================================
"""

import tkinter as tk
from tkinter import scrolledtext, font
import threading
import torch
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast
import whisper
import edge_tts
import asyncio
import tempfile
import speech_recognition as sr
import os
import pickle
import pygame

# --- PATHS ---
# Prefer whichever fine-tuned checkpoint is present (both load as a full
# state_dict). mbart_lora_finetuned.pt is the current best model.
_PT_CANDIDATES = [
    os.path.join("Assignment1_mBART", "mbart_lora_finetuned.pt"),
    os.path.join("Assignment1_mBART", "mbart_en_es_finetuned.pt"),
]
FINETUNED_PT = next((p for p in _PT_CANDIDATES if os.path.exists(p)), _PT_CANDIDATES[0])
RAG_INDEX    = os.path.join("Assignment1_mBART", "rag_index.pkl")
LORA_DIR     = os.path.join("Assignment1_mBART", "lora_adapter_38k")

# --- HELPER FUNCTION: TEXT TO SPEECH (Edge-TTS) ---
def generate_voice_audio(text, target_language):
    if target_language == "es":
        voice_model = "es-ES-AlvaroNeural"
    else:
        voice_model = "en-US-ChristopherNeural"

    communicate = edge_tts.Communicate(text, voice_model)
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    temp_filename = temp_file.name
    temp_file.close()

    asyncio.run(communicate.save(temp_filename))
    return temp_filename


# --- OUTPUT POLISH: capitalize, punctuate, and (Spanish only) add ¿ / ¡ ---
def polish_output(text, target_lang):
    """Tidy raw translation for display + TTS. The ¿/¡ wrapping is Spanish-only;
    capitalization and final punctuation apply to both directions."""
    t = (text or "").strip()
    if not t:
        return t
    # Capitalize the first alphabetic char (so a leading ¿/¡ doesn't absorb it).
    for i, ch in enumerate(t):
        if ch.isalpha():
            t = t[:i] + ch.upper() + t[i + 1:]
            break
    if target_lang == "es":
        if t.endswith("?") and "¿" not in t:
            t = "¿" + t
        elif t.endswith("!") and "¡" not in t:
            t = "¡" + t
    if t[-1] not in ".?!":
        t += "."
    return t


# --- MODEL LOADING WITH PRIORITY CHAIN ---
def load_translation_model(update_ui_callback):
    """
    Priority: fine-tuned .pt -> LoRA adapter -> base mBART.
    Returns (model, model_label, is_peft)
    """
    MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"
    base_model = MBartForConditionalGeneration.from_pretrained(MODEL_NAME)

    # 1) Full fine-tuned weights
    if os.path.exists(FINETUNED_PT):
        update_ui_callback("Status: Loading fine-tuned weights (best model)...")
        state_dict = torch.load(FINETUNED_PT, map_location="cpu")
        base_model.load_state_dict(state_dict)
        base_model.eval()
        return base_model, "Fine-tuned mBART (38k pairs)", False

    # 2) LoRA adapter
    if os.path.isdir(LORA_DIR):
        try:
            from peft import PeftModel
            update_ui_callback("Status: Loading LoRA adapter...")
            model = PeftModel.from_pretrained(base_model, LORA_DIR)
            model.eval()
            return model, "mBART + LoRA adapter", True
        except Exception as e:
            print(f"LoRA load failed ({e}), falling back to base model.")

    # 3) Base pretrained mBART
    update_ui_callback("Status: Using base pretrained mBART-50...")
    base_model.eval()
    return base_model, "Base mBART-50 (pretrained)", False


# --- RAG EXACT-MATCH SHORTCUT (optional) ---
# Manual overrides for phrases the neural model mistranslates (e.g. greetings).
# Applied on top of the loaded RAG index and always win.
MANUAL_RAG_EN2ES = {
    # greetings
    "good morning": "buenos días",
    "good evening": "buenas noches",
    "good night": "buenas noches",
    "good afternoon": "buenas tardes",
    # common phrases the neural model mistranslates
    "how old are you": "¿cuántos años tienes?",
    "happy birthday": "feliz cumpleaños",
    "how much does this cost": "¿cuánto cuesta esto?",
    "see you later": "hasta luego",
    "see you tomorrow": "hasta mañana",
    "the check please": "la cuenta por favor",
    "what is your name": "¿cómo te llamas?",
    "i do not feel well": "no me siento bien",
    "turn left": "gira a la izquierda",
    "turn right": "gira a la derecha",
    "i am lost": "estoy perdido",
    "call the police": "llama a la policía",
}
MANUAL_RAG_ES2EN = {
    # greetings
    "buenos días": "good morning",
    "buenas noches": "good evening",
    "buenas tardes": "good afternoon",
    # common phrases
    "feliz cumpleaños": "happy birthday",
    "hasta luego": "see you later",
    "hasta mañana": "see you tomorrow",
    "la cuenta por favor": "the check please",
    "la cuenta, por favor": "the check please",  # comma variant (real speech)
    "como te llamas": "what is your name",
    "no me siento bien": "i do not feel well",
    "estoy perdido": "i am lost",
    "llama a la policía": "call the police",
}


def load_rag_index():
    lookup_en2es, lookup_es2en = {}, {}
    if os.path.exists(RAG_INDEX):
        try:
            with open(RAG_INDEX, "rb") as f:
                data = pickle.load(f)
            # Build a simple exact-match lookup: english -> spanish
            lookup_en2es = {en.strip().lower(): es for en, es in zip(data["rag_en"], data["rag_es"])}
            lookup_es2en = {es.strip().lower(): en for en, es in zip(data["rag_en"], data["rag_es"])}
            print(f"RAG index loaded: {len(lookup_en2es)} dictionary pairs")
        except Exception as e:
            print(f"RAG index load failed ({e}) - continuing without it.")
    # Apply manual greeting overrides (always, even if the pickle is missing).
    lookup_en2es.update(MANUAL_RAG_EN2ES)
    lookup_es2en.update(MANUAL_RAG_ES2EN)
    return lookup_en2es, lookup_es2en


# --- THE BACKGROUND AI THREAD (autonomous loop, model calls updated) ---
def ai_processing_thread(update_ui_callback):
    try:
        update_ui_callback("Status: Booting Models (This takes a moment)...")

        # 1. Load Models
        asr_model = whisper.load_model("small")
        MODEL_NAME = "facebook/mbart-large-50-many-to-many-mmt"
        tokenizer = MBart50TokenizerFast.from_pretrained(MODEL_NAME)
        model, model_label, is_peft = load_translation_model(update_ui_callback)
        rag_en2es, rag_es2en = load_rag_index()

        pygame.mixer.init()
        recognizer = sr.Recognizer()
        recognizer.pause_threshold = 1.5

        with sr.Microphone() as source:
            update_ui_callback("Status: Profiling room noise for 2 seconds...")
            recognizer.adjust_for_ambient_noise(source, duration=2)

            update_ui_callback(f"Status: Ready! Model: {model_label}")

            # The Infinite Autonomous Loop
            while not stop_event.is_set():
                update_ui_callback(f"Status: 🎙️ Listening... ({model_label})")
                try:
                    # Listen for audio, auto-stops when silence is detected
                    audio_data = recognizer.listen(source, timeout=1, phrase_time_limit=15)
                except sr.WaitTimeoutError:
                    continue  # Loop back and keep checking if no one spoke

                update_ui_callback("Status: ⏳ Silence detected. Processing...")

                # Save audio to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_wav:
                    temp_wav.write(audio_data.get_wav_data())
                    temp_wav_path = temp_wav.name

                # Transcribe with anti-hallucination guardrails
                transcription = asr_model.transcribe(
                    temp_wav_path,
                    condition_on_previous_text=False
                )
                recognized_text = transcription["text"].strip()
                detected_lang = transcription["language"]
                os.remove(temp_wav_path)

                if not recognized_text:
                    continue

                update_ui_callback("Status: ⚙️ Routing & Translating...")

                # Dynamic Logic (Whisper's language detection = autonomous routing)
                if detected_lang == "en":
                    src_code, tgt_code, target_audio_lang = "en_XX", "es_XX", "es"
                    lang_label = "[Detected: English]"
                    rag_lookup = rag_en2es
                elif detected_lang == "es":
                    src_code, tgt_code, target_audio_lang = "es_XX", "en_XX", "en"
                    lang_label = "[Detected: Spanish]"
                    rag_lookup = rag_es2en
                else:
                    update_ui_callback("Status: ⚠️ Could not clearly hear English or Spanish. Listening again...")
                    continue

                # --- LAYER 1: RAG exact-match shortcut ---
                key = recognized_text.strip().lower().rstrip(".,!?")
                if key in rag_lookup:
                    translated_text = rag_lookup[key]
                    method_tag = "RAG dictionary"
                else:
                    # --- LAYER 2: mBART translation ---
                    tokenizer.src_lang = src_code
                    inputs = tokenizer(recognized_text, return_tensors="pt")

                    with torch.no_grad():
                        if is_peft and detected_lang == "es":
                            # LoRA fallback only: adapter was trained EN->ES,
                            # so disable it for the reverse direction
                            with model.disable_adapter():
                                generated_tokens = model.generate(
                                    **inputs,
                                    forced_bos_token_id=tokenizer.lang_code_to_id[tgt_code],
                                    num_beams=5,
                                    no_repeat_ngram_size=3,
                                    early_stopping=True,
                                )
                        else:
                            generated_tokens = model.generate(
                                **inputs,
                                forced_bos_token_id=tokenizer.lang_code_to_id[tgt_code],
                                num_beams=5,
                                no_repeat_ngram_size=3,
                                early_stopping=True,
                            )

                    translated_text = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
                    method_tag = model_label

                # Polish the translation (capitalize / punctuate / add ¿¡ for Spanish)
                # before it is displayed and spoken.
                translated_text = polish_output(translated_text, target_audio_lang)

                final_original = f"{lang_label} {recognized_text}"
                final_translated = f"{translated_text}   [{method_tag}]"

                update_ui_callback("Status: 🔊 Speaking translation...", final_original, final_translated)

                # Speak Translation (Edge-TTS + pygame)
                audio_output_path = generate_voice_audio(translated_text, target_audio_lang)
                pygame.mixer.music.load(audio_output_path)
                pygame.mixer.music.play()

                # Wait for audio to finish playing so it doesn't hear itself
                while pygame.mixer.music.get_busy() and not stop_event.is_set():
                    pygame.time.Clock().tick(10)

                pygame.mixer.music.unload()
                os.remove(audio_output_path)

    except Exception as e:
        update_ui_callback(f"Status: Error occurred - {str(e)}")


# --- TKINTER UI SETUP (MAIN THREAD) ---
def update_ui_from_thread(status_text, original_text=None, translated_text=None):
    status_label.config(text=status_text)

    if original_text is not None and translated_text is not None:
        text_heard.config(state=tk.NORMAL)
        text_heard.delete(1.0, tk.END)
        text_heard.insert(tk.END, original_text)
        text_heard.config(state=tk.DISABLED)

        text_translated.config(state=tk.NORMAL)
        text_translated.delete(1.0, tk.END)
        text_translated.insert(tk.END, translated_text)
        text_translated.config(state=tk.DISABLED)


def on_closing():
    status_label.config(text="Status: Shutting down AI threads...")
    stop_event.set()
    root.destroy()


# --- TEST BUTTONS: manual side-by-side model comparison ---
# These load their OWN cached copies of each model (independent of the
# autonomous loop above, which is left completely untouched). Loading is
# lazy (first click only) and runs in a background thread so the UI stays
# responsive. Note: each cached model is ~2.3GB of RAM.
TEST_SENTENCE = "hello how are you"
_test_tokenizer = None
_test_finetuned = None
_test_lora = None


def _get_test_tokenizer():
    global _test_tokenizer
    if _test_tokenizer is None:
        _test_tokenizer = MBart50TokenizerFast.from_pretrained(
            "facebook/mbart-large-50-many-to-many-mmt"
        )
    return _test_tokenizer


def _load_test_finetuned():
    global _test_finetuned
    if _test_finetuned is None:
        base = MBartForConditionalGeneration.from_pretrained(
            "facebook/mbart-large-50-many-to-many-mmt"
        )
        state_dict = torch.load(FINETUNED_PT, map_location="cpu")
        base.load_state_dict(state_dict)
        base.eval()
        _test_finetuned = base
    return _test_finetuned


def _load_test_lora():
    global _test_lora
    if _test_lora is None:
        from peft import PeftModel
        base = MBartForConditionalGeneration.from_pretrained(
            "facebook/mbart-large-50-many-to-many-mmt"
        )
        model = PeftModel.from_pretrained(base, LORA_DIR)
        model.eval()
        _test_lora = model
    return _test_lora


def _translate_en_es(model, tokenizer, text):
    # Both test models were trained EN->ES, so translate in that direction.
    tokenizer.src_lang = "en_XX"
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.lang_code_to_id["es_XX"],
            num_beams=5,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]


def _append_test_result(label, original, translated):
    # Append (don't overwrite) so both model outputs stay visible to compare.
    text_translated.config(state=tk.NORMAL)
    text_translated.insert(tk.END, f"{label}\n  IN : {original}\n  OUT: {translated}\n\n")
    text_translated.see(tk.END)
    text_translated.config(state=tk.DISABLED)


def run_test(kind):
    def worker():
        root.after(0, lambda: btn_test_mine.config(state=tk.DISABLED))
        root.after(0, lambda: btn_test_lora.config(state=tk.DISABLED))
        try:
            tokenizer = _get_test_tokenizer()
            if kind == "mine":
                if not os.path.exists(FINETUNED_PT):
                    root.after(0, lambda: _append_test_result(
                        "[My Model — Best fine-tuned mBART]", TEST_SENTENCE,
                        f"ERROR: weights not found at {FINETUNED_PT}"))
                    return
                root.after(0, lambda: status_label.config(
                    text="Status: Loading fine-tuned model for test (first time is slow)..."))
                model = _load_test_finetuned()
                label = "[My Model — Best fine-tuned mBART]"
            else:
                if not os.path.isdir(LORA_DIR):
                    root.after(0, lambda: _append_test_result(
                        "[LoRA Adapter, BLEU 28.44]", TEST_SENTENCE,
                        f"ERROR: adapter not found at {LORA_DIR}"))
                    return
                root.after(0, lambda: status_label.config(
                    text="Status: Loading LoRA adapter for test (first time is slow)..."))
                model = _load_test_lora()
                label = "[LoRA Adapter, BLEU 28.44]"

            root.after(0, lambda: status_label.config(text="Status: Running test translation..."))
            result = _translate_en_es(model, tokenizer, TEST_SENTENCE)
            root.after(0, lambda: _append_test_result(label, TEST_SENTENCE, result))
            root.after(0, lambda: status_label.config(text="Status: Test complete."))
        except Exception as e:
            msg = str(e)
            root.after(0, lambda: _append_test_result("[Test error]", TEST_SENTENCE, msg))
            root.after(0, lambda: status_label.config(text="Status: Test failed - see output box."))
        finally:
            root.after(0, lambda: btn_test_mine.config(state=tk.NORMAL))
            root.after(0, lambda: btn_test_lora.config(state=tk.NORMAL))

    threading.Thread(target=worker, daemon=True).start()


# Initialize Tkinter Window
root = tk.Tk()
root.title("Smart Auto-Detect AI Translator")
root.geometry("700x500")
root.configure(padx=20, pady=20)
root.protocol("WM_DELETE_WINDOW", on_closing)

# Styling
title_font = font.Font(family="Helvetica", size=16, weight="bold")
label_font = font.Font(family="Helvetica", size=12)

tk.Label(root, text="🎙️ Hands-Free Autonomous Translator", font=title_font).pack(pady=(0, 10))
tk.Label(root, text="Speak clearly in English or Spanish. The AI will automatically detect, translate, and reply. Fine-tuned mBART + RAG dictionary + autonomous VAD.", wraplength=600).pack(pady=(0, 20))

# Status Bar
status_label = tk.Label(root, text="Status: Initializing...", font=label_font, fg="blue")
status_label.pack(pady=(0, 20))

# What the AI Heard Box
tk.Label(root, text="What the AI Heard:", font=label_font, anchor="w").pack(fill="x")
text_heard = scrolledtext.ScrolledText(root, height=4, font=("Helvetica", 11), bg="#f4f4f4")
text_heard.pack(fill="x", pady=(0, 15))
text_heard.config(state=tk.DISABLED)

# Translation Box
tk.Label(root, text="Translation Output:", font=label_font, anchor="w").pack(fill="x")
text_translated = scrolledtext.ScrolledText(root, height=4, font=("Helvetica", 11), bg="#f4f4f4")
text_translated.pack(fill="x")
text_translated.config(state=tk.DISABLED)

# Test Buttons (manual side-by-side model comparison, independent of the loop)
button_frame = tk.Frame(root)
button_frame.pack(pady=(15, 0))

btn_test_mine = tk.Button(
    button_frame,
    text="Test My Model (Best)",
    command=lambda: run_test("mine"),
)
btn_test_mine.pack(side=tk.LEFT, padx=5)

btn_test_lora = tk.Button(
    button_frame,
    text="Test LoRA Adapter (BLEU 28.44)",
    command=lambda: run_test("lora"),
)
btn_test_lora.pack(side=tk.LEFT, padx=5)

# Start the background AI Thread
stop_event = threading.Event()
ai_thread = threading.Thread(target=ai_processing_thread, args=(update_ui_from_thread,), daemon=True)
ai_thread.start()

# Start the GUI Loop
root.mainloop()
