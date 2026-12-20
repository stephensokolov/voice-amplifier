# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["sounddevice>=0.5", "numpy"]
# ///
"""Checks that sound sent into BlackHole 2ch comes back out of it."""
import numpy as np, sounddevice as sd, threading, time
info = sd.query_devices("BlackHole 2ch")
sr = int(info["default_samplerate"])
print(f"BlackHole 2ch current rate: {sr} Hz")
tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr)).astype(np.float32)
levels = []
def rec():
    with sd.InputStream(device="BlackHole 2ch", channels=1, samplerate=sr,
                        callback=lambda d, f, t, s: levels.append(float(np.abs(d).max()))):
        time.sleep(3)
t = threading.Thread(target=rec); t.start(); time.sleep(0.5)
with sd.OutputStream(device="BlackHole 2ch", channels=1, samplerate=sr) as out:
    out.write(tone.reshape(-1, 1))
t.join()
peak = max(levels) if levels else 0
print(f"BlackHole loopback peak: {peak:.3f} ->", "WORKING" if peak > 0.05 else "NOT passing audio")
