import argparse
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # macOS: use CPU for ops MPS lacks

FORMATS = {  # name -> (extension, soundfile arguments)
    "ogg": ("ogg", dict(format="OGG", subtype="OPUS")),  # WhatsApp-compatible
    "mp3": ("mp3", dict(format="MP3")),
    "wav": ("wav", dict(format="WAV")),
}
LANGS = {"en": "en-us", "es": "es-419"}  # espeak phonemizer codes

import soundfile as sf
from zipvoice.luxvoice import LuxTTS

def pick_device(requested="auto"):
    """auto -> cuda (NVIDIA) > mps (Apple Silicon) > cpu."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

ROOT = Path(__file__).parent
VOICES = ROOT / "Voices"
AUDIO_EXT = {".wav", ".ogg", ".mp3", ".flac", ".m4a", ".opus"}

p = argparse.ArgumentParser(description="Text to speech with a cloned voice (LuxTTS)")
p.add_argument("--lang", default="en", choices=LANGS, help="text language / phonemizer: en or es")
p.add_argument("--format", default="ogg", choices=FORMATS, help="output format (ogg = WhatsApp-compatible Opus)")
p.add_argument("--voice", help="folder name inside Voices (e.g. Ron, Bri)")
p.add_argument("--clip", type=int, default=1, help="which clip in the voice folder, 1 = largest, 2 = next largest...")
p.add_argument("--ref", help="specific reference audio file (overrides --voice)")
p.add_argument("--text", required=True, help="text to speak")
p.add_argument("--out", help="output file name (default: timestamp), saved in voices-generated/<voice>/")
p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="auto picks cuda, then mps (Mac), then cpu")
p.add_argument("--steps", type=int, default=4)
p.add_argument("--long-ref", action="store_true", help="experimental: allow --ref-seconds above 30 (Whisper long-form)")
p.add_argument("--ref-seconds", type=float, default=10, help="seconds of the reference to use (max 30 unless --long-ref)")
args = p.parse_args()

# Whisper (used to transcribe the reference) cannot take more than 30 s of audio
if args.long_ref:
    os.environ["LUX_LONG_REF"] = "1"
elif args.ref_seconds > 30:
    print("--ref-seconds limited to 30 (Whisper limit)")
    args.ref_seconds = 30

# must be set before the tokenizer reads it
os.environ["LUX_LANG"] = LANGS[args.lang]

if args.ref:
    ref = Path(args.ref)
    name = ref.stem
elif args.voice:
    folder = VOICES / args.voice
    clips = [f for f in folder.glob("*") if f.suffix.lower() in AUDIO_EXT]
    if not clips:
        raise SystemExit(f"No audio files found in {folder}")
    # clips sorted by size (longest first); --clip picks which one
    clips.sort(key=lambda f: f.stat().st_size, reverse=True)
    if not 1 <= args.clip <= len(clips):
        raise SystemExit(f"--clip must be between 1 and {len(clips)} for {args.voice}")
    ref = clips[args.clip - 1]
    name = args.voice
else:
    raise SystemExit("Pass --voice <folder> or --ref <file>")

out_dir = ROOT / "voices-generated" / name / args.lang
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / (args.out or f"{datetime.now():%Y%m%d_%H%M%S}_clip{args.clip}.{FORMATS[args.format][0]}")
print(f"Reference: {ref}")

device = pick_device(args.device)
print(f"Device: {device}")
tts = LuxTTS("YatharthS/LuxTTS", device=device)
prompt = tts.encode_prompt(str(ref), duration=args.ref_seconds, rms=0.01)
wav = tts.generate_speech(args.text, prompt, num_steps=args.steps)
sf.write(out, wav.numpy().squeeze(), 48000, **FORMATS[args.format][1])
print("saved", out)
