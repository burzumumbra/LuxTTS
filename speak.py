import argparse
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")

import soundfile as sf
from zipvoice.luxvoice import LuxTTS

ROOT = Path(__file__).parent
VOICES = ROOT / "Voices"
AUDIO_EXT = {".wav", ".ogg", ".mp3", ".flac", ".m4a", ".opus"}

p = argparse.ArgumentParser(description="Text to speech with a cloned voice (LuxTTS)")
p.add_argument("--voice", help="folder name inside Voices (e.g. Ron, Bri)")
p.add_argument("--ref", help="specific reference audio file (overrides --voice)")
p.add_argument("--text", required=True, help="text to speak")
p.add_argument("--out", help="output file name (default: timestamp .wav), saved in voices-generated/<voice>/")
p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
p.add_argument("--steps", type=int, default=4)
p.add_argument("--ref-seconds", type=float, default=10, help="seconds of the reference to use")
args = p.parse_args()

if args.ref:
    ref = Path(args.ref)
    name = ref.stem
elif args.voice:
    folder = VOICES / args.voice
    clips = [f for f in folder.glob("*") if f.suffix.lower() in AUDIO_EXT]
    if not clips:
        raise SystemExit(f"No audio files found in {folder}")
    # use the largest file (longest clip) as the reference
    ref = max(clips, key=lambda f: f.stat().st_size)
    name = args.voice
else:
    raise SystemExit("Pass --voice <folder> or --ref <file>")

out_dir = ROOT / "voices-generated" / name
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / (args.out or f"{datetime.now():%Y%m%d_%H%M%S}.wav")
print(f"Reference: {ref}")

tts = LuxTTS("YatharthS/LuxTTS", device=args.device)
prompt = tts.encode_prompt(str(ref), duration=args.ref_seconds, rms=0.01)
wav = tts.generate_speech(args.text, prompt, num_steps=args.steps)
sf.write(out, wav.numpy().squeeze(), 48000)
print("saved", out)
