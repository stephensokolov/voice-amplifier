# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mlx-whisper>=0.4", "mlx-audio[stt]>=0.6.12", "numpy"]
# ///
"""Transcribe saved phrases with Cohere and Whisper side by side. Usage: uv run compare.py [N latest clips]"""
import sys, wave, time
from pathlib import Path
import numpy as np

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
clips = sorted((Path(__file__).parent / "phrases").glob("*.wav"), key=lambda p: p.stat().st_mtime)[-n:]

def load(p):
    with wave.open(str(p)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    peak = float(np.max(np.abs(x))) or 1.0
    return (x * min(0.5 / peak, 50.0)).astype(np.float32)

from mlx_audio.stt import load as load_stt
import mlx_whisper
cohere = load_stt("CohereLabs/cohere-transcribe-2.0")
W = "mlx-community/whisper-large-v3-turbo"
prev = ""
for p in clips:
    a = load(p)
    t = time.perf_counter(); c = cohere.generate(a, language="en", transcript_mode="clean", sample_rate=16000).text.strip(); tc = time.perf_counter() - t
    t = time.perf_counter(); w = mlx_whisper.transcribe(a, path_or_hf_repo=W, language="en", condition_on_previous_text=False, temperature=0.0)["text"].strip(); tw = time.perf_counter() - t
    wp = mlx_whisper.transcribe(a, path_or_hf_repo=W, language="en", condition_on_previous_text=False, temperature=0.0, initial_prompt=prev or None)["text"].strip()
    prev = (prev + " " + wp).strip()[-200:]
    print(f"\n{p.name}\n  cohere  ({tc:.2f}s): {c}\n  whisper ({tw:.2f}s): {w}\n  whisper+context   : {wp}")
