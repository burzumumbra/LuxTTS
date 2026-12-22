"""Local web UI for LuxTTS: manage voices, write text, pick a phonemizer, generate audio.

Run:  .\\.venv\\Scripts\\python.exe app.py
"""
import os
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # macOS: use CPU for ops MPS lacks

import gradio as gr
import soundfile as sf
import torch
from zipvoice.luxvoice import LuxTTS

ROOT = Path(__file__).parent.resolve()
VOICES = ROOT / "Voices"
OUTPUT = ROOT / "voices-generated"
AUDIO_EXT = {".wav", ".ogg", ".mp3", ".flac", ".m4a", ".opus"}

# label shown in the UI -> espeak phonemizer code
PHONEMIZERS = {
    "English (en-us)": "en-us",
    "Español latino (es-419)": "es-419",
    "Español España (es)": "es",
}
# phonemizer code -> sub folder used for generated audio
LANG_DIR = {"en-us": "en", "es-419": "es", "es": "es-es"}

# output format label -> (file extension, soundfile arguments)
FORMATS = {
    "OGG Opus (WhatsApp voice note)": ("ogg", dict(format="OGG", subtype="OPUS")),
    "MP3": ("mp3", dict(format="MP3")),
    "WAV (lossless)": ("wav", dict(format="WAV")),
}

# Whisper (used to transcribe the reference) cannot take more than 30 s of audio
MAX_REF_SECONDS = 30
MAX_LONG_REF_SECONDS = 120  # experimental long-form limit

NEW_VOICE = "➕ New voice"

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
_model = None
_lock = threading.Lock()
_prompt_cache = {}


def get_model():
    global _model
    if _model is None:
        _model = LuxTTS("YatharthS/LuxTTS", device=DEVICE)
    return _model


def list_voices():
    VOICES.mkdir(exist_ok=True)
    return sorted(d.name for d in VOICES.iterdir() if d.is_dir())


def list_clips(voice):
    """Clips of a voice, longest first, as (label, filename) pairs."""
    if not voice:
        return []
    folder = VOICES / voice
    files = [f for f in folder.glob("*") if f.suffix.lower() in AUDIO_EXT]
    files.sort(key=lambda f: f.stat().st_size, reverse=True)
    out = []
    for f in files:
        try:
            label = f"{f.name} ({sf.info(str(f)).duration:.0f}s)"
        except Exception:
            label = f.name
        out.append((label, f.name))
    return out


def clip_path(voice, clip):
    """Path of the selected reference clip, for the audio player."""
    if not voice or not clip:
        return None
    path = VOICES / voice / clip
    return str(path) if path.exists() else None


def on_voice_change(voice):
    clips = list_clips(voice)
    return gr.update(choices=clips, value=clips[0][1] if clips else None)


def clean_name(name):
    return re.sub(r"[^\w\- ]", "", name or "", flags=re.UNICODE).strip()


def existing_clips_md(target):
    if target == NEW_VOICE or not target:
        return ""
    clips = list_clips(target)
    if not clips:
        return f"**{target}** has no clips yet."
    return f"**{target}** currently has {len(clips)} clip(s):\n" + "\n".join(f"- {label}" for label, _ in clips)


def on_target_change(target):
    is_new = target == NEW_VOICE
    return gr.update(visible=is_new, value="" if not is_new else None), existing_clips_md(target)


def add_voice(target, name, files):
    nothing = (gr.update(),) * 5
    name = clean_name(name) if target == NEW_VOICE else target
    if not name:
        return ("Enter a name for the new voice (letters, numbers, spaces, - and _).", *nothing)
    if not files:
        return ("Select at least one audio file.", *nothing)
    folder = VOICES / name
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        src = Path(f if isinstance(f, str) else f.name)
        if src.suffix.lower() not in AUDIO_EXT:
            continue
        dst = folder / src.name
        n = 1
        while dst.exists():  # never overwrite an existing clip
            dst = folder / f"{src.stem} ({n}){src.suffix}"
            n += 1
        shutil.copy2(src, dst)
        saved.append(dst.name)
    if not saved:
        return ("No supported audio files (wav, ogg, mp3, flac, m4a, opus).", *nothing)
    clips = list_clips(name)
    names = list_voices()
    return (
        f"Saved {len(saved)} file(s) to Voices/{name}/",
        gr.update(choices=names, value=name),  # Generate tab: voice
        gr.update(choices=clips, value=clips[0][1] if clips else None),  # Generate tab: clip
        gr.update(choices=[NEW_VOICE] + names, value=name),  # target
        gr.update(visible=False, value=""),  # new name box
        gr.update(value=None),  # clear uploaded files
    )


def generate(voice, clip, phonemizer, fmt, text, steps, ref_seconds, long_ref, t_shift, speed, smooth):
    if not voice:
        raise gr.Error("Pick a voice (or add one in the 'Add voice' tab).")
    if not clip:
        raise gr.Error("This voice has no audio clips.")
    if not text or not text.strip():
        raise gr.Error("Write some text to generate.")
    code = PHONEMIZERS[phonemizer]
    ref_seconds = min(float(ref_seconds), MAX_LONG_REF_SECONDS if long_ref else MAX_REF_SECONDS)
    ref = VOICES / voice / clip
    with _lock:  # one generation at a time; LUX_LANG is process-global
        os.environ["LUX_LANG"] = code
        os.environ["LUX_LONG_REF"] = "1" if long_ref else "0"
        tts = get_model()
        key = (str(ref), ref.stat().st_mtime, float(ref_seconds))
        if key not in _prompt_cache:
            _prompt_cache[key] = tts.encode_prompt(str(ref), duration=float(ref_seconds), rms=0.01)
        wav = tts.generate_speech(
            text.strip(),
            _prompt_cache[key],
            num_steps=int(steps),
            t_shift=float(t_shift),
            speed=float(speed),
            return_smooth=bool(smooth),
        )
    out_dir = OUTPUT / voice / LANG_DIR[code]
    out_dir.mkdir(parents=True, exist_ok=True)
    ext, sf_args = FORMATS[fmt]
    out = out_dir / f"{datetime.now():%Y%m%d_%H%M%S}.{ext}"
    sf.write(str(out), wav.numpy().squeeze(), 48000, **sf_args)
    return str(out), f"Saved to {out.relative_to(ROOT)}"


voices = list_voices()
first_clips = list_clips(voices[0]) if voices else []

with gr.Blocks(title="LuxTTS") as demo:
    gr.Markdown(f"# LuxTTS voice studio\nRunning on **{DEVICE}**. Generated audio is saved in `voices-generated/<voice>/<language>/`.")

    with gr.Tab("Generate"):
        with gr.Row():
            with gr.Column():
                voice = gr.Dropdown(voices, value=voices[0] if voices else None, label="Voice")
                clip = gr.Dropdown(first_clips, value=first_clips[0][1] if first_clips else None, label="Reference clip")
                preview = gr.Audio(
                    value=clip_path(voices[0], first_clips[0][1]) if first_clips else None,
                    label="Reference clip (play / pause / seek)",
                    type="filepath",
                    interactive=False,
                )
                phonemizer = gr.Radio(list(PHONEMIZERS), value="English (en-us)", label="Phonemizer")
                fmt = gr.Radio(list(FORMATS), value="OGG Opus (WhatsApp voice note)", label="Output format")
                text = gr.Textbox(lines=6, label="Text", placeholder="Write what the voice should say...")
                with gr.Accordion("Advanced", open=False):
                    steps = gr.Slider(1, 8, value=4, step=1, label="Sampling steps (3-4 is best)")
                    ref_seconds = gr.Slider(1, MAX_LONG_REF_SECONDS, value=10, step=1, label=f"Seconds of reference used (over {MAX_REF_SECONDS} needs the experimental option below)")
                    long_ref = gr.Checkbox(False, label="Experimental: allow reference longer than 30 s (Whisper long-form)")
                    t_shift = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="t_shift (higher = better quality, more errors)")
                    speed = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="Speed")
                    smooth = gr.Checkbox(False, label="Smooth output (try if it sounds metallic)")
                btn = gr.Button("Generate", variant="primary")
            with gr.Column():
                audio = gr.Audio(label="Result", type="filepath")
                status = gr.Markdown()
        voice.change(on_voice_change, voice, clip)
        clip.change(clip_path, [voice, clip], preview)
        btn.click(
            generate,
            [voice, clip, phonemizer, fmt, text, steps, ref_seconds, long_ref, t_shift, speed, smooth],
            [audio, status],
        )

    with gr.Tab("Add voice"):
        gr.Markdown(
            "Upload one or more reference clips (3 s or longer, clean speech) to a **new** or an **existing** voice. "
            "Files are copied to `Voices/<name>/`; existing clips are never overwritten."
        )
        target = gr.Dropdown([NEW_VOICE] + voices, value=NEW_VOICE, label="Add to")
        new_name = gr.Textbox(label="New voice name")
        existing_md = gr.Markdown()
        new_files = gr.File(label="Audio files", file_count="multiple", file_types=["audio"])
        add_btn = gr.Button("Save", variant="primary")
        add_status = gr.Markdown()
        target.change(on_target_change, target, [new_name, existing_md])
        add_btn.click(
            add_voice,
            [target, new_name, new_files],
            [add_status, voice, clip, target, new_name, new_files],
        ).then(existing_clips_md, target, existing_md)

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True, allowed_paths=[str(ROOT)])
