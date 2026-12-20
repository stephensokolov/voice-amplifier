#!/bin/bash
# Hold your iPhone (Continuity mic) close. Set the call app microphone to BlackHole 2ch.
cd "$(dirname "$0")" && ~/.local/bin/uv run amplify.py --input "iPhone" --output "BlackHole 2ch"
