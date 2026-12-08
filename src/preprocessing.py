"""Generate original-vs-CLAHE preview images using training samples only."""
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / "results" / "splits" / "train.csv"
OUTPUT_DIR = ROOT / "results" / "preprocessing_preview"
CLASSES = ("Cr", "In", "Pa", "PS", "RS", "Sc")


def apply_clahe(image):
    """Apply CLAHE to a grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def main():
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"Training manifest not found: {SPLIT_FILE}. "
            "Run python src/create_splits.py first."
        )

    with SPLIT_FILE.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0

    for class_name in CLASSES:
        sample = next((row for row in rows if row["label"] == class_name), None)
        if sample is None:
            raise ValueError(f"No training image found for class {class_name}")

        image_path = ROOT / Path(sample["image_path"])
        original = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if original is None:
            raise ValueError(f"Could not read image: {image_path}")

        enhanced = apply_clahe(original)
        cv2.imwrite(str(OUTPUT_DIR / f"{class_name}_original.png"), original)
        cv2.imwrite(str(OUTPUT_DIR / f"{class_name}_clahe.png"), enhanced)
        saved += 2

    print("PREPROCESSING PREVIEW COMPLETE")
    print(f"CLAHE settings: clipLimit=2.0, tileGridSize=(8, 8)")
    print(f"Images saved: {saved}")
    print(f"Output folder: {OUTPUT_DIR}")
    print("Note: Original dataset files were not modified.")


if __name__ == "__main__":
    main()
