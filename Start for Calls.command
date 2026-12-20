#!/bin/bash
# Whisper close to the front of the Yeti USB mic. Set the call app microphone to BlackHole 2ch.
cd "$(dirname "$0")" \&\& ~/.local/bin/uv run amplify.py --input "Yeti" --output "BlackHole 2ch"
