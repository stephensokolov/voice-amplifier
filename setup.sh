#!/bin/bash
# One-time setup. Installs uv (a Python manager, no Homebrew needed) and the Kokoro voice model.
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  echo "Installing uv into ~/.local/bin ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
mkdir -p models
for f in kokoro-v1.0.onnx voices-v1.0.bin; do
  [ -s "models/$f" ] || curl -L --fail -o "models/$f" \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/$f"
done
echo "Done. Open a new Terminal window, then run:  cd \"$(pwd)\" && uv run amplify.py --text 'Sound check.'"
