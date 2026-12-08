"""Inspect NEU-CLS images without modifying the dataset."""
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset" / "NEU-CLS"
GRAPH_DIR = ROOT / "results" / "graphs"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_ROOT}\n"
            "Create dataset/NEU-CLS and place each class in a subfolder."
        )

    counts = Counter()
    dimensions = Counter()
    unreadable = []

    for class_dir in sorted(p for p in DATASET_ROOT.iterdir() if p.is_dir()):
        for path in sorted(class_dir.rglob("*")):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                unreadable.append(path)
                continue
            counts[class_dir.name] += 1
            dimensions[image.shape] += 1

    print("\nNEU-CLS DATASET SUMMARY")
    print("-" * 45)
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")
    print("-" * 45)
    print(f"Readable images: {sum(counts.values())}")
    print(f"Dimensions (height, width): {dict(dimensions)}")
    print(f"Unreadable images: {len(unreadable)}")

    if unreadable:
        print("First unreadable files:")
        for path in unreadable[:10]:
            print(path.relative_to(ROOT))

    if counts:
        GRAPH_DIR.mkdir(parents=True, exist_ok=True)
        labels = sorted(counts)
        plt.figure(figsize=(9, 5))
        plt.bar(labels, [counts[label] for label in labels])
        plt.title("NEU-CLS Class Distribution")
        plt.xlabel("Class")
        plt.ylabel("Readable image count")
        plt.tight_layout()
        output = GRAPH_DIR / "class_distribution.png"
        plt.savefig(output, dpi=150)
        plt.close()
        print(f"Chart saved to: {output}")


if __name__ == "__main__":
    main()
