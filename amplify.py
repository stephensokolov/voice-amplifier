# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "mlx-whisper>=0.4",
#   "mlx-audio[stt]>=0.6.12",
#   "kokoro-onnx>=0.4",
#   "sounddevice>=0.5",
#   "numpy",
# ]
# ///
"""Voice Amplifier: whisper into the mic, hear a normal voice out.

Everything runs on this Mac. Nothing is sent over the network
(models are downloaded once on first run, then used offline).

Pipeline: mic -> phrase detection -> Cohere Transcribe or Whisper (MLX, on-device) -> Kokoro TTS -> speaker.

Run:   uv run amplify.py
Help:  uv run amplify.py --help
"""

from __future__ import annotations

import argparse
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
SR_IN = 16000          # Whisper wants 16 kHz mono
BLOCK = 480            # 30 ms blocks
PLAY_SR = 48000        # playback rate that call apps and BlackHole expect

# Whisper sometimes invents these on near-silence.
HALLUCINATIONS = {
    "", "you", "thank you", "thank you.", "thanks for watching", "thanks for watching!",
    "bye", "bye.", ".", "...", "okay.", "so",
}


# Non-speech sounds. Whisper writes these as "(coughs)", "[laughter]", "*sneezes*",
# or spells them out ("ha ha", "achoo", "ahem"). They are removed before Eric speaks.
_SOUND_TAGS = re.compile(
    r"[\(\[\*][^\)\]\*]{0,30}(?:cough|sneez|laugh|chuckl|giggl|snort|sniff|clear|breath|sigh|"
    r"noise|sound|music|inaudible|silence|blank)[^\)\]\*]{0,30}[\)\]\*]|[\u266a\u266b]",
    re.IGNORECASE,
)
_NOISE_WORDS = re.compile(
    r"\b(?:(?:ha|hah|he|heh|hee)(?:[\s,-]+(?:ha|hah|he|heh|hee))+|ha(?:ha)+h?|he(?:he)+|"
    r"a+h?[ck]+h?o{2,}|ahem)\b[.!?,]*",
    re.IGNORECASE,
)


def clean(text: str) -> str:
    """Drop coughs, sneezes and laughs; keep real words."""
    text = _SOUND_TAGS.sub(" ", text)
    text = _NOISE_WORDS.sub(" ", text)
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    text = re.sub(r"^[\s.,!?-]+", "", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _block_rms(audio: np.ndarray) -> np.ndarray:
    n = len(audio) // BLOCK
    return np.sqrt(np.mean(audio[: n * BLOCK].reshape(n, BLOCK) ** 2, axis=1))


def mute_bursts(audio: np.ndarray, level: float, floor: float,
                max_burst_s: float = 0.5) -> tuple[np.ndarray, float]:
    """Silence loud bursts (coughs, sneezes, laughs) and keep the whispered parts.

    Whispers on this mic stay well under `level` (30 ms RMS); coughs go far above it.
    Each burst is muted from where it rises above `floor` until its tail decays back below it.
    Returns the cleaned audio and how many seconds were muted.
    """
    rms = _block_rms(audio)
    n = len(rms)
    hot = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if rms[i] > level:
            core = i
            while core < n and rms[core] > level * 0.5:
                core += 1
            if (core - i) * BLOCK / SR_IN > max_burst_s:
                i = core  # a long loud stretch is speech (e.g. reading aloud), not a cough: keep it
                continue
            s = max(0, i - 2)
            while s > 0 and rms[s - 1] > floor:
                s -= 1
            e = i
            while e < n and rms[e] > floor:
                e += 1
            hot[s:min(n, e + 2)] = True
            i = e + 2
        else:
            i += 1
    if not hot.any():
        return audio, 0.0
    out = audio.copy()
    for k in np.flatnonzero(hot):
        out[k * BLOCK:(k + 1) * BLOCK] = 0.0
    return out, float(hot.sum()) * BLOCK / SR_IN


def longest_run(audio: np.ndarray, threshold: float) -> float:
    """Longest stretch (seconds) of audio above threshold."""
    run = best = 0
    for v in _block_rms(audio):
        run = run + 1 if v > threshold else 0
        best = max(best, run)
    return best * BLOCK / SR_IN


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- speech out
class Speaker:
    """Kokoro TTS. Plays on a background thread so the mic loop never blocks."""

    def __init__(self, voice: str, speed: float, device, on_busy, monitor=False):
        from kokoro_onnx import Kokoro

        onnx, voices = MODELS / "kokoro-v1.0.onnx", MODELS / "voices-v1.0.bin"
        if not onnx.exists() or not voices.exists():
            sys.exit("Kokoro model files missing. Run ./setup.sh first.")
        self.tts = Kokoro(str(onnx), str(voices))
        self.voice, self.speed, self.device = voice, speed, device
        self.monitor = monitor  # False, None (= Mac's default output), or a device name/number
        self._streams: dict = {}
        self.on_busy = on_busy  # callback(bool): tells the mic to ignore our own voice
        self.q: queue.Queue[str] = queue.Queue()          # sentences waiting to be voiced
        self.aq: queue.Queue = queue.Queue()              # voiced sentences waiting to be played
        threading.Thread(target=self._run, daemon=True).start()
        threading.Thread(target=self._player, daemon=True).start()
        self.tts.create("Ready.", voice=voice, speed=speed, lang="en-us")  # warm up

    def _stream(self, device):
        """One output stream per device, opened once and kept open. Re-opening the device for
        every sentence races with call apps (Webex) that are holding it, and fails with
        PortAudio errors like -50 / -10863."""
        key = repr(device)
        st = self._streams.get(key)
        if st is None:
            st = sd.OutputStream(samplerate=PLAY_SR, channels=1, dtype="float32", device=device)
            st.start()
            self._streams[key] = st
        return st

    def _play_on(self, device, audio) -> None:
        data = np.asarray(audio, dtype=np.float32).reshape(-1, 1)
        for attempt in (1, 2):
            try:
                self._stream(device).write(data)
                return
            except Exception as e:  # device reset under us: reopen once and retry
                st = self._streams.pop(repr(device), None)
                try:
                    if st is not None:
                        st.close()
                except Exception:
                    pass
                if attempt == 2:
                    raise
                log(f"  (audio device hiccup: {e}; reopening)")
                time.sleep(0.3)

    def _play(self, audio, sr) -> None:
        # Kokoro makes 24 kHz audio. Opening a device at 24 kHz can force it (e.g. BlackHole) to
        # switch rate, which breaks call apps listening at 48 kHz. Always play at 48 kHz.
        if sr != PLAY_SR:
            n = int(len(audio) * PLAY_SR / sr)
            audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
        if self.monitor is False:
            self._play_on(self.device, audio)
            return
        # play to the call (e.g. BlackHole) and to your own headphones at the same time
        t = threading.Thread(target=self._play_on, args=(self.monitor, audio))
        t.start()
        self._play_on(self.device, audio)
        t.join()

    @staticmethod
    def split(text: str) -> list[str]:
        """Sentences, so Eric can start on the first while the rest are prepared.
        Very long sentences are also split at a comma."""
        out = []
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            while len(sent) > 160 and ", " in sent[60:]:
                cut = sent.index(", ", 60) + 1
                out.append(sent[:cut]); sent = sent[cut:].strip()
            if sent:
                out.append(sent)
        return out

    def say(self, text: str) -> None:
        for part in self.split(text):
            self.q.put(part)

    def wait(self) -> None:
        self.q.join()
        self.aq.join()

    def _run(self) -> None:  # text -> audio
        while True:
            text = self.q.get()
            try:
                t0 = time.perf_counter()
                audio, sr = self.tts.create(text, voice=self.voice, speed=self.speed, lang="en-us")
                log(f"  tts {time.perf_counter() - t0:.2f}s")
                self.aq.put((audio, sr))
            except Exception as e:
                log(f"  speech error: {e}")
            finally:
                self.q.task_done()

    def _player(self) -> None:  # audio -> speakers / call
        while True:
            audio, sr = self.aq.get()
            try:
                self.on_busy(True)
                self._play(audio, sr)
                time.sleep(0.15)  # let the room echo die down
            except Exception as e:
                log(f"  playback error: {e}")
            finally:
                self.aq.task_done()
                self.on_busy(self.aq.unfinished_tasks > 0 or self.q.unfinished_tasks > 0)


# ---------------------------------------------------------------- speech in
class Transcriber:
    def __init__(self, model: str):
        import mlx_whisper

        self.mlx_whisper, self.model = mlx_whisper, model
        log(f"Loading Whisper model {model} (first run downloads it)...")
        self.transcribe(np.zeros(SR_IN, dtype=np.float32))  # warm up / download

    def transcribe(self, audio: np.ndarray) -> str:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-4:
            audio = (audio * min(0.5 / peak, 50.0)).astype(np.float32)  # whispers are quiet: boost to a normal level
        r = self.mlx_whisper.transcribe(
            audio,
            path_or_hf_repo=self.model,
            language="en",
            condition_on_previous_text=False,
            temperature=0.0,
        )
        segs = [s for s in r.get("segments", []) if s.get("no_speech_prob", 0) < 0.6]
        self.last_conf = (  # how sure Whisper is that this was real speech
            max((s.get("no_speech_prob", 0) for s in segs), default=1.0),
            min((s.get("avg_logprob", -9) for s in segs), default=-9.0),
        )
        return " ".join(s["text"].strip() for s in segs).strip()


class CohereTranscriber:
    """Cohere Transcribe 2 via mlx-audio. Same interface as Transcriber."""

    def __init__(self, model: str):
        from mlx_audio.stt import load

        log(f"Loading Cohere model {model} (first run downloads it)...")
        self.model = load(model)
        self.last_conf = (0.0, 0.0)  # Cohere gives no confidence scores; its output is trusted as-is
        self.transcribe(np.zeros(SR_IN, dtype=np.float32))  # warm up

    def transcribe(self, audio: np.ndarray) -> str:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 1e-4:
            audio = (audio * min(0.5 / peak, 50.0)).astype(np.float32)  # whispers are quiet: boost to a normal level
        r = self.model.generate(audio, language="en", transcript_mode="clean", sample_rate=SR_IN)
        return (r.text or "").strip()


class PhraseDetector:
    """Energy-based phrase detection, tuned for whispers.

    Calibrates to room noise at startup. A phrase starts when level rises
    above noise * start_ratio and ends after `silence_ms` below it.
    """

    def __init__(self, start_ratio: float, silence_ms: int, min_ms: int = 250, max_s: float = 60):
        self.start_ratio = start_ratio
        self.silence_blocks = max(1, silence_ms * SR_IN // 1000 // BLOCK)
        self.min_blocks = max(1, min_ms * SR_IN // 1000 // BLOCK)
        self.max_blocks = int(max_s * SR_IN / BLOCK)
        self.noise = None
        self.reset()

    def reset(self):
        self.buf: list[np.ndarray] = []
        self.pre: list[np.ndarray] = []  # 300 ms of lead-in so first syllable isn't clipped
        self.active = False
        self.quiet = 0
        self.loud = 0
        self.run = 0  # consecutive loud blocks

    def calibrate(self, blocks: list[np.ndarray]):
        levels = sorted(float(np.sqrt(np.mean(b**2))) for b in blocks)
        self.noise = max(levels[len(levels) // 2], 1e-4)

    def feed(self, block: np.ndarray) -> np.ndarray | None:
        level = float(np.sqrt(np.mean(block**2)))
        loud = level > self.noise * self.start_ratio
        if not self.active:
            self.pre = (self.pre + [block])[-10:]
            if loud:
                self.active, self.buf, self.quiet = True, list(self.pre), 0
                self.loud = 1
            elif level < self.noise * 1.3:
                # slowly track room noise while idle, but never learn a soft whisper as "noise"
                self.noise = 0.99 * self.noise + 0.01 * max(level, 1e-4)
            return None
        self.buf.append(block)
        if loud:
            self.loud, self.run = self.loud + 1, self.run + 1
            # a brief blip of room noise (under 0.1 s) doesn't restart the silence countdown
            if self.run >= 3:
                self.quiet = 0
            else:
                self.quiet += 1
        else:
            self.run = 0
            self.quiet += 1
        if self.quiet >= self.silence_blocks or len(self.buf) >= self.max_blocks:
            phrase, enough = np.concatenate(self.buf), self.loud >= self.min_blocks
            self.reset()
            return phrase if enough else None
        return None


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description="Whisper in, normal voice out. All on-device.")
    p.add_argument("--voice", default="am_eric", help="Kokoro voice (default am_eric)")
    p.add_argument("--speed", type=float, default=1.0, help="speaking rate, e.g. 0.9 or 1.1")
    p.add_argument("--asr", choices=["cohere", "whisper"], default="cohere",
                   help="speech-to-text engine (default cohere)")
    p.add_argument("--cohere", default="CohereLabs/cohere-transcribe-2.0",
                   help="Cohere model. Faster, less accurate: CohereLabs/cohere-transcribe-2.0-nano")
    p.add_argument("--whisper", default="mlx-community/whisper-large-v3-turbo",
                   help="Whisper model (with --asr whisper)")
    p.add_argument("--input", default=None, help="mic device name or number")
    p.add_argument("--output", default=None, help="speaker device name or number (e.g. BlackHole 2ch)")
    p.add_argument("--sensitivity", type=float, default=1.8,
                   help="how far above room noise counts as speech. Lower = more sensitive")
    p.add_argument("--pause-ms", type=int, default=900,
                   help="silence that ends a phrase. Lower = faster, but may cut you off")
    p.add_argument("--monitor", nargs="?", const="", default=None, metavar="DEVICE",
                   help="also play Eric to you (Mac's default output, or a named device). For calls")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--save-phrases", action="store_true",
                   help="save each detected phrase to phrases/ as a .wav, to check what the mic heard")
    p.add_argument("--meter", action="store_true", help="show a live mic level bar while idle")
    p.add_argument("--cough-level", type=float, default=0.1,
                   help="sounds louder than this are treated as coughs/sneezes/laughs and muted. "
                        "Raise it if your voice comes back and words get dropped")
    p.add_argument("--trust-nospeech", type=float, default=0.2,
                   help="a short phrase like 'thank you' is spoken only if Whisper's no-speech score is below this")
    p.add_argument("--trust-logprob", type=float, default=-0.5,
                   help="...and its confidence is above this (closer to 0 = more confident)")
    p.add_argument("--text", help="skip the mic: just speak this text (sound check)")
    a = p.parse_args()

    if a.list_devices:
        print(sd.query_devices())
        return

    dev = lambda d: int(d) if d is not None and d.isdigit() else d  # noqa: E731
    muted = threading.Event()
    monitor = False if a.monitor is None else (dev(a.monitor) if a.monitor else None)
    # Stop listening while Eric talks only if he is audible in the room (otherwise the mic would
    # hear him). When he goes only into a call (BlackHole), keep listening so you can keep talking.
    out_name = str(sd.query_devices(dev(a.output), "output")["name"]) if not a.text else ""
    def _in_ears(name: str) -> bool:  # headphones: the room mic can't hear Eric
        return any(k in name.lower() for k in ("airpods", "headphone", "beats", "buds", "bose", "sony wh"))
    mon_name = "" if monitor is False or a.text else str(sd.query_devices(monitor, "output")["name"])
    eric_audible = (monitor is not False and not _in_ears(mon_name)) or \
                   ("blackhole" not in out_name.lower() and not _in_ears(out_name))
    def on_busy(busy: bool) -> None:
        if busy and eric_audible:
            muted.set()
        else:
            muted.clear()
    speaker = Speaker(a.voice, a.speed, dev(a.output), on_busy, monitor=monitor)

    if a.text:
        speaker.say(a.text)
        speaker.wait()  # wait until it has been spoken
        return

    asr = CohereTranscriber(a.cohere) if a.asr == "cohere" else Transcriber(a.whisper)
    det = PhraseDetector(a.sensitivity, a.pause_ms)
    blocks: queue.Queue[np.ndarray] = queue.Queue()

    def on_audio(indata, frames, t, status):
        blocks.put(indata[:, 0].copy())

    def open_mic():
        st = sd.InputStream(samplerate=SR_IN, channels=1, blocksize=BLOCK, dtype="float32",
                            device=dev(a.input), callback=on_audio)
        st.start()
        return st

    while True:  # the mic may not be ready yet (e.g. iPhone mic paused): wait for it
        try:
            mic = open_mic()
            break
        except Exception as e:
            log(f"Mic not available yet ({e}). Unpause or reconnect it; retrying...")
            time.sleep(2)
            try:
                sd._terminate(); sd._initialize()
            except Exception:
                pass
    if True:
        log("Calibrating to room noise. Stay quiet for 1 second...")
        det.calibrate([blocks.get() for _ in range(SR_IN // BLOCK)])
        log(f"Mic: {sd.query_devices(dev(a.input), 'input')['name']}   "
            f"Output: {sd.query_devices(dev(a.output), 'output')['name']}")
        log(f"Noise level {det.noise:.4f}. Speech starts above {det.noise * det.start_ratio:.4f}. "
            "Listening. Ctrl-C to quit.")
        n = 0
        if a.save_phrases:
            (HERE / "phrases").mkdir(exist_ok=True)
        while True:
            try:
                block = blocks.get(timeout=2)
            except queue.Empty:
                # mic went away (e.g. iPhone mic paused or disconnected): wait for it, then carry on
                log("  (mic stopped sending audio; waiting for it to come back...)")
                try:
                    mic.close()
                except Exception:
                    pass
                tries = 0
                while True:
                    time.sleep(2)
                    tries += 1
                    try:
                        waited = 0.0
                        while speaker.aq.unfinished_tasks and waited < 5:  # let Eric finish, but don't hang on a stuck device
                            time.sleep(0.2); waited += 0.2
                        for st in list(speaker._streams.values()):
                            try:
                                st.close()
                            except Exception:
                                pass
                        speaker._streams.clear()
                        sd._terminate(); sd._initialize()  # refresh the device list so a returning mic is found
                        mic = open_mic()
                        break
                    except Exception as e:
                        if tries % 5 == 1:  # say why every ~10 s, so it never looks frozen
                            log(f"  (still waiting for the mic: {e})")
                        continue
                log(f"  (mic back: {sd.query_devices(dev(a.input), 'input')['name']})")
                det.reset()
                continue
            if muted.is_set():          # don't hear our own output
                det.reset()
                continue
            phrase = det.feed(block)
            if a.meter:
                # one short line, redrawn in place (a line wider than the window makes it scroll)
                lvl = float(np.sqrt(np.mean(block**2)))
                bar = "#" * min(20, int(lvl / (det.noise * det.start_ratio) * 10))
                if det.active:
                    left = (det.silence_blocks - det.quiet) * BLOCK / SR_IN
                    status = f"hearing you, {left:4.1f}s"
                else:
                    status = "waiting         "
                print(f"\r|{bar:<20}| {status}", end="", flush=True)
            if phrase is None:
                continue
            if a.meter:
                print()
            if a.save_phrases:
                import wave
                n += 1
                f = HERE / "phrases" / f"{time.strftime('%H%M%S')}-{n}.wav"
                with wave.open(str(f), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR_IN)
                    w.writeframes((np.clip(phrase, -1, 1) * 32767).astype(np.int16).tobytes())
                log(f"  saved {f.name} ({len(phrase) / SR_IN:.1f}s, peak {np.max(np.abs(phrase)):.3f})")
            speech_level = det.noise * det.start_ratio
            phrase, muted_s = mute_bursts(phrase, a.cough_level, max(0.012, det.noise * 2.5))
            if muted_s:
                log(f"  (muted {muted_s:.1f}s of cough/laugh/sneeze)")
                if longest_run(phrase, speech_level) < 0.2:
                    log("  (nothing left but noise; skipped)")
                    continue
            t0 = time.perf_counter()
            raw = asr.transcribe(phrase)
            dt = time.perf_counter() - t0
            text = clean(raw)
            if text != raw:
                log(f"  (removed sounds: {raw!r})")
            if not re.search(r"\w", text):
                log(f"  (heard {len(phrase) / SR_IN:.1f}s but no words came out)")
                continue
            # Whisper invents "Thank you." etc. from noise. Keep them only when it is
            # confident it heard real speech, so a genuine "thank you" still gets through.
            nsp, logp = asr.last_conf
            if re.sub(r"[^\w\s]", "", text.lower()).strip() in {re.sub(r"[^\w\s]", "", h) for h in HALLUCINATIONS} \
                    and not (nsp < a.trust_nospeech and logp > a.trust_logprob):
                log(f"  (ignored as likely noise: {text!r}, no-speech {nsp:.2f}, confidence {logp:.2f})")
                continue
            if a.save_phrases:
                log(f"  (no-speech {nsp:.2f}, confidence {logp:.2f})")
            log(f"> {text}   [asr {dt:.2f}s]")
            speaker.say(text)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
