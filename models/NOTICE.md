# Modèles

Les fichiers ONNX de ce dossier viennent d'OpenCV Zoo.

- `palm_detection_mediapipe_2023feb.onnx` — détection de paume
- `handpose_estimation_mediapipe_2023feb.onnx` — 21 points de la main
- `face_detection_yunet_2026may.onnx` — détection du visage et des yeux

Les modèles de mains sont des conversions des modèles MediaPipe Hands de Google.
Licence : Apache License 2.0
Copyright : Google LLC / OpenCV Zoo contributors

YuNet détecte le visage pour coller le masque.
Licence : MIT
Copyright : Shiqi Yu / OpenCV Zoo contributors

Source : https://github.com/opencv/opencv_zoo

Téléchargement : `./scripts/download-models.sh`
