# Runtime model directory

This directory is ignored except for this guidance file. At runtime it may contain:

- `face_svm.pkl` — locally trained identity classifier; create it with `train_face_classifier.py` and treat it as biometric data.
- `yolov8n-face.pt` — downloaded automatically from the upstream YOLO face 1.0.0 release and verified with SHA-256.
- `gesture_recognizer.task` — downloaded automatically from the upstream MediaPipe model store and verified with SHA-256.

Model binaries are intentionally not distributed by this repository. Their upstream licenses and usage terms apply.
