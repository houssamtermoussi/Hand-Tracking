#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"

download() {
  local name="$1"
  local url="$2"
  local sha="$3"
  local dest="$MODELS/$name"

  if [[ -f "$dest" ]] && echo "$sha  $dest" | sha256sum --check --status; then
    echo "OK  $name"
    return
  fi

  echo "Téléchargement de $name..."
  curl -L --fail --retry 3 -o "$dest.tmp" "$url"
  echo "$sha  $dest.tmp" | sha256sum --check --status
  mv "$dest.tmp" "$dest"
  echo "OK  $name"
}

download \
  "palm_detection_mediapipe_2023feb.onnx" \
  "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx" \
  "78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c"

download \
  "handpose_estimation_mediapipe_2023feb.onnx" \
  "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx" \
  "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c"

download \
  "face_detection_yunet_2026may.onnx" \
  "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx" \
  "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"

echo "Modèles prêts dans $MODELS"
