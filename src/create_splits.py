"""Create reproducible, stratified train/validation/test CSV manifests for NEU-CLS."""
import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset" / "NEU-CLS"
OUTPUT_DIR = ROOT / "results" / "splits"

CLASSES = ("Cr", "In", "Pa", "PS", "RS", "Sc")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


def class_from_path(path: Path) -> str | None:
    # Supports both class subfolders and filenames such as Cr_37.bmp.
    if path.parent != DATASET_ROOT and path.parent.name in CLASSES:
        return path.parent.name
    prefix = path.stem.split("_", maxsplit=1)[0]
    return prefix if prefix in CLASSES else None


def main() -> None:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    records = []
    for path in sorted(DATASET_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        label = class_from_path(path)
        if label is None:
            raise ValueError(f"Could not infer class for image: {path}")
        records.append({
            "image_path": path.relative_to(ROOT).as_posix(),
            "label": label,
        })

    counts = Counter(record["label"] for record in records)
    missing = [label for label in CLASSES if counts[label] == 0]
    if missing:
        raise ValueError(f"No images found for classes: {missing}")

    train_records, remaining = train_test_split(
        records,
        test_size=1.0 - TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=[record["label"] for record in records],
    )

    validation_fraction_of_remaining = VALIDATION_SIZE / (VALIDATION_SIZE + TEST_SIZE)
    validation_records, test_records = train_test_split(
        remaining,
        train_size=validation_fraction_of_remaining,
        random_state=RANDOM_STATE,
        stratify=[record["label"] for record in remaining],
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": train_records,
        "validation": validation_records,
        "test": test_records,
    }

    for split_name, split_records in splits.items():
        output_path = OUTPUT_DIR / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("image_path", "label"))
            writer.writeheader()
            writer.writerows(sorted(split_records, key=lambda row: row["image_path"]))

    print("\nSTRATIFIED DATA SPLIT")
    print(f"Random state: {RANDOM_STATE}")
    print("-" * 58)
    print(f"{'Class':<12}{'Train':>10}{'Validation':>14}{'Test':>10}")
    for label in CLASSES:
        row = [sum(r["label"] == label for r in splits[name])
               for name in ("train", "validation", "test")]
        print(f"{label:<12}{row[0]:>10}{row[1]:>14}{row[2]:>10}")

    print("-" * 58)
    for split_name, split_records in splits.items():
        print(f"{split_name.capitalize():<12}{len(split_records):>10}")
    print(f"\nCSV manifests saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
