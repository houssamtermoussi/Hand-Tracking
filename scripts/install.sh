#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
SHARE_DIR="${HOME}/.local/share/hand-tracking/models"

"$ROOT/scripts/download-models.sh"

cargo install --path "$ROOT" --root "${HOME}/.local" --force --locked --bin hand

ASSET_DIR="${HOME}/.local/share/hand-tracking"
mkdir -p "$BIN_DIR" "$SHARE_DIR" "$ASSET_DIR"
install -m 644 "$ROOT/models/palm_detection_mediapipe_2023feb.onnx" "$SHARE_DIR/"
install -m 644 "$ROOT/models/handpose_estimation_mediapipe_2023feb.onnx" "$SHARE_DIR/"
install -m 644 "$ROOT/models/face_detection_yunet_2026may.onnx" "$SHARE_DIR/"
install -m 644 "$ROOT/assets/overlays/spider.png" "$ASSET_DIR/spider.png"

ICON_ROOT="${HOME}/.local/share/icons/hicolor"
for size in 16 24 32 48 64 128 256 512; do
  dest="$ICON_ROOT/${size}x${size}/apps"
  mkdir -p "$dest"
  install -m 644 "$ROOT/assets/icons/hicolor/${size}x${size}/apps/hand-tracking.png" \
    "$dest/hand-tracking.png"
done

APP_DIR="${HOME}/.local/share/applications"
mkdir -p "$APP_DIR"
DESKTOP_SRC="$ROOT/assets/hand-tracking.desktop"
DESKTOP_DST="$APP_DIR/hand-tracking.desktop"
sed "s|^Exec=hand$|Exec=${BIN_DIR}/hand|" "$DESKTOP_SRC" > "$DESKTOP_DST"
chmod 644 "$DESKTOP_DST"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "$ICON_ROOT" >/dev/null 2>&1 || true
fi

echo "Commande installée: hand"
echo "Tu peux maintenant taper: hand"
echo "Ou ouvrir « Suivi des mains » depuis le menu des applications."
