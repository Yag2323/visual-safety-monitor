"""Train the local face-identity SVM from a consented image dataset.

The dataset must contain one subdirectory per identity. Neither source images
nor the trained classifier should be committed because both are biometric data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = PROJECT_ROOT / "models" / "face_svm.pkl"
IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


def collect_embeddings(
    dataset_dir: Path,
    mtcnn: MTCNN,
    resnet: InceptionResnetV1,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one FaceNet embedding per readable, detected face."""
    embeddings: list[np.ndarray] = []
    labels: list[str] = []

    identity_dirs = sorted(path for path in dataset_dir.iterdir() if path.is_dir())
    for identity_dir in identity_dirs:
        print(f"Processing identity: {identity_dir.name}")
        image_paths = sorted(
            path
            for path in identity_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  Skipping unreadable image: {image_path.name}")
                continue

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            face = mtcnn(image_rgb)
            if face is None:
                print(f"  No face detected: {image_path.name}")
                continue

            with torch.no_grad():
                embedding = resnet(face.unsqueeze(0).to(device))

            embeddings.append(embedding.cpu().numpy().reshape(-1))
            labels.append(identity_dir.name)

    return np.asarray(embeddings), np.asarray(labels)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a FaceNet embedding classifier from local images."
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="Directory containing one subdirectory per identity.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Classifier output path (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device used while creating embeddings.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot access a CUDA device.")
    return torch.device(requested)


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    identity_dirs = [path for path in dataset_dir.iterdir() if path.is_dir()]
    if len(identity_dirs) < 2:
        raise ValueError("The dataset must contain at least two identity directories.")

    device = resolve_device(args.device)
    print(f"Creating embeddings on {device}...")
    mtcnn = MTCNN(image_size=160, margin=0, device=device)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    embeddings, labels = collect_embeddings(dataset_dir, mtcnn, resnet, device)
    unique_labels = np.unique(labels)
    if len(embeddings) == 0:
        raise RuntimeError("No embeddings were created; check the images and face detection.")
    if len(unique_labels) < 2:
        raise RuntimeError("Usable faces were detected for fewer than two identities.")

    print(
        f"Training SVM with {len(embeddings)} faces "
        f"across {len(unique_labels)} identities..."
    )
    classifier = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        probability=True,
        random_state=42,
    )
    classifier.fit(embeddings, labels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, output_path)
    print(f"Classifier saved to: {output_path}")
    print("Treat this file as biometric data and do not commit it.")


if __name__ == "__main__":
    main()
