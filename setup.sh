#!/usr/bin/env bash
set -euo pipefail

VOX_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$VOX_DIR/.venv"

echo "[vox] Creating Python 3.12 venv at $VENV_DIR..."
uv venv --clear --python 3.12 "$VENV_DIR"

echo "[vox] Installing qwen-tts + soundfile..."
uv pip install --python "$VENV_DIR/bin/python" -U qwen-tts soundfile

chmod +x "$VOX_DIR/vox"
mkdir -p "$HOME/.local/bin"
ln -sf "$VOX_DIR/vox" "$HOME/.local/bin/vox"

echo "[vox] Done! Linked ~/.local/bin/vox -> $VOX_DIR/vox"
"$VOX_DIR/vox" check
