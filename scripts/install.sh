#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
SHARE_DIR="${HOME}/.local/share/hand-tracking/models"

"$ROOT/scripts/download-models.sh"

cargo install --path "$ROOT" --root "${HOME}/.local" --force --locked --bin hand

mkdir -p "$BIN_DIR" "$SHARE_DIR"
install -m 644 "$ROOT/models/palm_detection_mediapipe_2023feb.onnx" "$SHARE_DIR/"
install -m 644 "$ROOT/models/handpose_estimation_mediapipe_2023feb.onnx" "$SHARE_DIR/"

echo "Commande installée: hand"
echo "Tu peux maintenant taper: hand"
