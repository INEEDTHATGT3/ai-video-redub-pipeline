# AI Video Re-Dub Pipeline

An automated pipeline that re-generates the narration of a video while keeping it in
sync with the picture. Drop a video into a watched folder and the pipeline transcribes
it, lets you edit the transcript, cleans up the grammar with a local LLM, synthesizes a
new voice track, and rebuilds the video so the visuals stay aligned with the new audio.

Built to remove the manual "transcribe → fix wording → re-record → re-sync" loop for
narrated screen recordings and lecture-style videos — fully offline, no cloud APIs.

## How it works

```
input/  ──(watcher.py detects new file)──▶  pipeline.py
                                             │
   1. Extract audio (ffmpeg)                 │
   2. Transcribe (faster-whisper, STT)       │
   3. You edit the transcript in your editor │
   4. Grammar cleanup (Ollama · llama3)      │
   5. Synthesize voice (local XTTS v2,       │
      edge-tts fallback)                     │
   6. Rebuild & re-sync video with           │
      freeze-frames to match new timing      ▼
   7. Concatenate segments (ffmpeg)  ──▶  output/
```

## Tech

Python (asyncio) · ffmpeg / ffprobe · faster-whisper (speech-to-text) ·
Ollama / llama3 (grammar correction) · Coqui XTTS v2 & edge-tts (text-to-speech) ·
watchdog (folder watcher)

## Prerequisites

- Python 3.10+, `ffmpeg` and `ffprobe` on PATH
- [Ollama](https://ollama.com) running locally with `llama3` pulled (`ollama pull llama3`)
- (Optional) A local XTTS v2 server on `http://127.0.0.1:8000/tts`; if unavailable the
  pipeline automatically falls back to `edge-tts`
- A voice reference sample named `dhruv_voice.wav` in the project root for XTTS cloning
  (not included — supply your own)

## Usage

```bash
pip install -r requirements.txt          # faster-whisper, edge-tts, watchdog, requests

# One-off run
python pipeline.py --input input/my_video.mp4

# Or watch the input/ folder and process new videos automatically
python watcher.py
```

## Repository layout

| File | Purpose |
|---|---|
| `pipeline.py` | Main pipeline — extract, transcribe, correct, synthesize, rebuild |
| `watcher.py` | Watches `input/` and triggers the pipeline on new videos |
| `get_test_video.py` | Downloads a small public test clip |
| `quick_test.py` | Smoke-tests the local Ollama endpoint |

> Note: `input/`, `output/`, `temp/`, the virtual environment, and the voice sample are
> gitignored. Paths resolve relative to the script location.
