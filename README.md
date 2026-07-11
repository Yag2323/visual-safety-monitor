# Visual Safety Monitor

A desktop computer-vision dashboard that combines identity recognition, attention cues, and gesture controls in a real-time PyQt interface. The application processes a webcam stream with YOLO face detection, FaceNet embeddings, a local SVM identity classifier, MediaPipe face landmarks, and MediaPipe gesture recognition.

This public portfolio copy contains source and setup documentation only. Face images, trained identity models, captures, recordings, coursework material, submission duplicates, and pretrained model binaries are deliberately excluded.

## Features

- Webcam capture with a live HUD, frame-rate display, session timer, and event log.
- Face detection with YOLO and identity classification using FaceNet embeddings plus an RBF SVM.
- Blink counting and prolonged-eye-closure alerts derived from face landmarks.
- Coarse left/forward/right head-orientation feedback and a heuristic smile indicator.
- Hand landmarks, finger counting, and MediaPipe gesture labels.
- `Thumb_Up` gesture shortcut for screenshots.
- `Victory` gesture shortcut for starting or stopping recording.
- Adjustable identity confidence threshold and CPU/CUDA selection at runtime.

## Repository layout

```text
.
├── visual_safety_monitor.py   # PyQt application and real-time inference pipeline
├── train_face_classifier.py   # CLI trainer for a consented local face dataset
├── data/README.md             # Required private dataset layout
├── models/README.md           # Runtime model locations and acquisition behavior
├── requirements.txt
└── .gitignore                 # Privacy and generated-artifact guardrails
```

## Installation

Python 3.12 was used for the curated source environment. A webcam is required for the live application.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For an NVIDIA GPU, install the PyTorch build appropriate for the local CUDA runtime before installing the remaining requirements. CPU execution is selected automatically when CUDA is unavailable.

## Prepare a private training dataset

Use only images for which every identifiable person has given informed consent. Keep the dataset outside the repository or under the ignored `data/` directory:

```text
private_faces/
├── Person_A/
│   ├── image_01.jpg
│   └── image_02.jpg
└── Person_B/
    ├── image_01.jpg
    └── image_02.jpg
```

Train the local classifier:

```powershell
python train_face_classifier.py C:\path\to\private_faces
```

The default output is `models/face_svm.pkl`. A different output path can be supplied explicitly:

```powershell
python train_face_classifier.py C:\path\to\private_faces --output C:\private\models\face_svm.pkl
```

The live app expects the default model location. The trainer discovers identity names from subdirectory names, validates that at least two usable identities exist, and no longer contains any machine-specific dataset path or fixed person list.

## Run

```powershell
python visual_safety_monitor.py
```

On first run, the application creates ignored `models/` and `output/` directories. If absent, it downloads the YOLO face detector from the upstream `akanametov/yolo-face` 1.0.0 release and the MediaPipe gesture recognizer from Google's model store. Both downloads are checked against pinned SHA-256 hashes before being installed. FaceNet may also populate the library's normal model cache. The identity panel remains disabled until `models/face_svm.pkl` exists.

Captured images are written to `output/captures/`; recordings are written to `output/recordings/`. Both locations are ignored by Git.

## Privacy and responsible use

- Face images, embeddings, and a trained identity classifier are biometric data. Do not commit, publish, or share them without explicit authorization.
- Obtain informed consent before collecting or processing anyone's face or recordings.
- Restrict local model and output files with appropriate operating-system access controls.
- This project is a prototype, not a certified security, medical, driver-monitoring, or workplace-safety system.

## Known limitations

- No held-out accuracy, false-match, demographic-bias, or latency benchmark is claimed by this repository.
- Drowsiness, head orientation, smile percentage, and finger count use heuristic thresholds tuned for demonstration conditions; they are not calibrated safety measurements.
- Model loading and first-run downloads occur on the GUI thread.
- Only the default camera index (`0`) is currently exposed.
- Identity recognition requires a locally trained SVM and is sensitive to lighting, pose, image quality, and dataset balance.
- Video recording uses OpenCV's `mp4v` codec, whose availability varies by platform build.

## Third-party models

Pretrained weights are not redistributed here. The app retrieves a YOLOv8 face model and MediaPipe gesture model on demand, while `facenet-pytorch` obtains its FaceNet weights through the library. Review and comply with each upstream model and package license before redistribution or commercial use.

No project-wide open-source license has been selected in this curated copy.
