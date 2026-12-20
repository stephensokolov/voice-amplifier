# Voice Amplifier

Whisper into the mic. A normal voice (Kokoro "Eric") speaks what you said. All processing is on your Mac.
Speech-to-text: Cohere Transcribe 2 (default) or Whisper (`--asr whisper`).

## Everyday use (in person)
`cd ~/projects/voice-amplifier && ~/.local/bin/uv run amplify.py`
Stay quiet for 1 second while it calibrates, then whisper. Eric speaks after 0.9 s of quiet, starting on the first sentence while the rest are prepared.

## Calls (WhatsApp, Zoom, Teams)
1. Hold your iPhone close as the mic (Continuity microphone). Easiest: double-click Start for Calls.command.
   Or: `cd ~/projects/voice-amplifier && ~/.local/bin/uv run amplify.py --input "iPhone" --output "BlackHole 2ch"`
2. To hear Eric yourself, add `--monitor` (best with AirPods; on speakers it pauses listening while Eric talks).
3. Set the call app's microphone to BlackHole 2ch. If the app has no mic setting (WhatsApp),
   set System Settings > Sound > Input to BlackHole 2ch, and set it back to the Studio Display mic after the call.

## Tuning
- Cuts you off mid-sentence: `--pause-ms 1200`
- Misses quiet whispers: `--sensitivity 1.5`  /  triggers on noise: `--sensitivity 2.5`
- Your voice is coming back and words get dropped: `--cough-level 0.3` (louder sounds are treated as coughs)
- Faster transcription: `--cohere CohereLabs/cohere-transcribe-2.0-nano`
- Faster speech: `--speed 1.1`
- Diagnostics: `--meter` (live level bar), `--save-phrases` (saves what the mic heard to phrases/)
- Devices: `--list-devices`, then `--input NAME --output NAME`
- Sound check: `--text "Sound check."`

## If a launcher won't open
`chmod +x ~/projects/voice-amplifier/*.command`

## Setup (already done on this Mac)
`./setup.sh` installs uv and downloads the voice model. BlackHole 2ch was installed with Homebrew.
