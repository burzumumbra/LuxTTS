# LuxTTS – setup guide for agents and new machines

Fork of [ysharma3501/LuxTTS](https://github.com/ysharma3501/LuxTTS) (remote `upstream`) with extra tooling
(remote `origin`: burzumumbra/LuxTTS):

- `speak.py` – CLI: text → speech with a cloned voice.
- `app.py` – Gradio web UI: add voices, preview clips, pick phonemizer/format, generate.
- Tokenizer patch: phonemizer language comes from env var `LUX_LANG` (default `en-us`).
- `modeling_utils.py` patch: env var `LUX_LONG_REF=1` enables Whisper long-form (experimental).

Tested on Windows 11 + NVIDIA RTX 3050 + Python 3.11 (CUDA 12.8 build of PyTorch).
Linux and macOS (Apple Silicon, MPS) were **not tested**; the code picks the device automatically
(`cuda` > `mps` > `cpu`) and the steps below should work with the noted changes. `piper_phonemize`
has Python 3.11 wheels for macOS (x86_64/arm64) and Linux (x86_64/aarch64).

## 1. Prerequisites

- Git and [uv](https://docs.astral.sh/uv/) (`pip install uv` also works). uv downloads Python for you.
- **Python 3.11.** Do not use a newer version: the `piper_phonemize` wheels (served from
  `https://k2-fsa.github.io/icefall/piper_phonemize.html`) are only published for specific
  Python versions, and 3.11 is the one verified here.
- Optional: NVIDIA GPU + driver (`nvidia-smi` must work), or an Apple Silicon Mac (uses MPS).
  Without either it runs on CPU (slower).
- Optional: ffmpeg, only needed to read mp3 references (wav/ogg/flac work without it).

## 2. Install

```bash
git clone https://github.com/burzumumbra/LuxTTS.git
cd LuxTTS
uv venv --python 3.11 .venv
```

Install PyTorch **first**, choosing one:

```bash
# NVIDIA GPU (CUDA 12.8 build; pick another cuXXX index if the driver is older)
uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cu128
# macOS (Apple Silicon uses MPS; the default PyPI wheel already supports it)
uv pip install --python .venv torch torchaudio
# Linux/Windows CPU only
uv pip install --python .venv torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Then the project requirements and the UI extras:

```bash
uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match
uv pip install --python .venv -r requirements-ui.txt
```

Python path of the venv: `.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Linux/macOS.
Use it explicitly (the commands below show the Windows form).

### Version pins that matter (do not "upgrade" them)

- `huggingface_hub>=0.34,<1.0` and `gradio>=5,<6`: Gradio 6 requires `huggingface_hub>=1.16`,
  which breaks `transformers<=4.57.6` (an `ImportError` at startup). `requirements-ui.txt` holds this.
- `transformers<=4.57.6`, `setuptools<81`: pinned by `requirements.txt`.
- After installing, `uv pip check --python .venv` should report no incompatibilities.

## 3. Platform notes

### macOS

- Use `.venv/bin/python` in every command. `--device auto` (default) selects `mps`; force with `--device mps|cpu`.
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set by `speak.py`/`app.py` so ops missing on MPS fall back to CPU.
- If MPS fails or gives garbage audio, run with `--device cpu` (UI: not selectable yet; set `DEVICE` in `app.py`).
- Install ffmpeg with `brew install ffmpeg` if mp3 references are needed.

### Windows

- Hugging Face tries to create symlinks and fails with `WinError 1314`. The scripts already set
  `HF_HUB_DISABLE_SYMLINKS=1`; set it yourself for any other Python code that loads the model
  (or enable Windows Developer Mode).
- A bare `python` may be the Microsoft Store alias. Always call the venv's python.
- Reading console output with UTF-8: `python -X utf8` (the phonemizers print IPA characters).

## 4. Verify the install

```bash
.venv/Scripts/python.exe -c "import torch; print(torch.cuda.is_available())"
.venv/Scripts/python.exe -c "from zipvoice.luxvoice import LuxTTS; LuxTTS('YatharthS/LuxTTS', device='cuda'); print('ok')"
# use device='mps' on Apple Silicon or device='cpu' without a GPU
```

The first model load downloads the weights and `openai/whisper-base` from Hugging Face (internet needed once).
Harmless warnings: missing `k2` (falls back to PyTorch), missing ffmpeg, symlink warning.

## 5. Voices and outputs (git-ignored, never commit them)

```
Voices/<VoiceName>/*.wav|ogg|mp3|flac|m4a|opus   reference clips (3+ s of clean speech)
voices-generated/<VoiceName>/<lang>/<timestamp>.<ext>   generated audio
```

`Voices/` and `voices-generated/` are in `.gitignore`. On a new machine the `Voices/` folder is empty:
add voices through the UI ("Add voice" tab) or copy clips into `Voices/<Name>/`.

## 6. Run

Web UI (opens a browser; model loads on the first generation):

```bash
.venv/Scripts/python.exe app.py
```

CLI:

```bash
.venv/Scripts/python.exe speak.py --voice Ron --lang en --text "Hello there."
.venv/Scripts/python.exe speak.py --voice Ron --lang es --text "Hola, ¿cómo estás?"
```

Useful options: `--clip N` (1 = longest clip of the voice), `--ref FILE` (explicit reference),
`--format ogg|mp3|wav` (default `ogg` = Opus, WhatsApp compatible), `--steps 4`,
`--ref-seconds 10`, `--device auto|cuda|mps|cpu`, `--long-ref` (experimental, see below).

## 7. Behaviour to know about

- **Phonemizers:** `en` → `en-us`, `es` → `es-419` (UI also offers `es`, Spain). The model was trained on
  English and Chinese, so Spanish output may have an accent. Chinese text is detected automatically and
  converted to pinyin; no phonemizer choice is needed.
- **Reference length:** Whisper transcribes the reference and accepts at most 30 s. Values above 30 are
  clamped. `--long-ref` (UI: experimental checkbox) sets `LUX_LONG_REF=1` to use Whisper long-form;
  quality with long references is unverified.
- **Concurrency:** `LUX_LANG`/`LUX_LONG_REF` are process-global, so the UI serializes generations with a lock.
- **Ports:** the UI uses Gradio's default port 7860. When testing in the background, launch on another port
  and stop only the process you started.

## 8. Git workflow

- `origin` = the user's fork, `upstream` = ysharma3501/LuxTTS. Default branch: `master`.
- Do not commit `.venv/`, `Voices/`, `voices-generated/` or model caches.
- Commit and push only when the user asks.
