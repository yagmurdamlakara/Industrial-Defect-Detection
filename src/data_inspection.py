"""Inspect NEU-CLS images in either class-folder or prefixed-filename layout."""
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset" / "NEU-CLS"
GRAPH_DIR = ROOT / "results" / "graphs"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
KNOWN_CLASSES = {"Cr", "In", "Pa", "PS", "RS", "Sc"}


def get_class_name(path: Path) -> str | None:
    """Return class from parent folder or filename prefix (for example Cr_37.bmp)."""
    if path.parent != DATASET_ROOT and path.parent.name in KNOWN_CLASSES:
        return path.parent.name

    prefix = path.stem.split("_", maxsplit=1)[0]
    if prefix in KNOWN_CLASSES:
        return prefix
    return None


def main():
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    counts = Counter()
    dimensions = Counter()
    unreadable = []
    unrecognized = []
    image_paths = sorted(
        path for path in DATASET_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    for path in image_paths:
        class_name = get_class_name(path)
        if class_name is None:
            unrecognized.append(path)
            continue

        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            unreadable.append(path)
            continue

        counts[class_name] += 1
        dimensions[image.shape] += 1

    print("\\nNEU-CLS DATASET SUMMARY")
    print("-" * 50)
    for class_name in sorted(KNOWN_CLASSES):
        print(f"{class_name}: {counts[class_name]}")
    print("-" * 50)
    print(f"Image files found: {len(image_paths)}")
    print(f"Readable and classified images: {sum(counts.values())}")
    print(f"Image dimensions (height, width): {dict(dimensions)}")
    print(f"Unreadable images: {len(unreadable)}")
    print(f"Unrecognized filenames/layout: {len(unrecognized)}")

    for label, paths in (("Unreadable", unreadable), ("Unrecognized", unrecognized)):
        if paths:
            print(f"\\nFirst {label.lower()} files:")
            for path in paths[:10]:
                print(path.relative_to(ROOT))

    if counts:
        GRAPH_DIR.mkdir(parents=True, exist_ok=True)
        labels = sorted(KNOWN_CLASSES)
        values = [counts[label] for label in labels]
        plt.figure(figsize=(9, 5))
        plt.bar(labels, values)
        plt.title("NEU-CLS Class Distribution")
        plt.xlabel("Class")
        plt.ylabel("Readable image count")
        plt.tight_layout()
        output = GRAPH_DIR / "class_distribution.png"
        plt.savefig(output, dpi=150)
        plt.close()
        print(f"\\nClass distribution chart saved to: {output}")


if __name__ == "__main__":
    main()
