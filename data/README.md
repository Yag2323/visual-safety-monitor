# Private dataset location

This directory is ignored except for this guidance file. If it is used locally, create one subdirectory per consented identity:

```text
data/
├── Person_A/
│   ├── 001.jpg
│   └── 002.jpg
└── Person_B/
    ├── 001.jpg
    └── 002.jpg
```

Run `python train_face_classifier.py data` from the repository root. Never commit face images or other biometric source data.
