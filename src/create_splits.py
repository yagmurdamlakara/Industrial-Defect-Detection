"""Create exact, reproducible per-class train/validation/test CSV manifests."""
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
TRAIN_PER_CLASS = 210
VALIDATION_PER_CLASS = 45
TEST_PER_CLASS = 45


def class_from_path(path: Path) -> str | None:
    # Supports class subfolders and filenames such as Cr_37.bmp.
    if path.parent != DATASET_ROOT and path.parent.name in CLASSES:
        return path.parent.name
    prefix = path.stem.split("_", maxsplit=1)[0]
    return prefix if prefix in CLASSES else None


def main() -> None:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATASET_ROOT}")

    records_by_class = {label: [] for label in CLASSES}
    for path in sorted(DATASET_ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        label = class_from_path(path)
        if label is None:
            raise ValueError(f"Could not infer class for image: {path}")
        records_by_class[label].append({
            "image_path": path.relative_to(ROOT).as_posix(),
            "label": label,
        })

    expected = TRAIN_PER_CLASS + VALIDATION_PER_CLASS + TEST_PER_CLASS
    for label, records in records_by_class.items():
        if len(records) != expected:
            raise ValueError(
                f"Class {label} has {len(records)} images; expected exactly {expected}."
            )

    splits = {"train": [], "validation": [], "test": []}
    for class_index, label in enumerate(CLASSES):
        records = records_by_class[label]
        train_records, remaining = train_test_split(
            records,
            train_size=TRAIN_PER_CLASS,
            random_state=RANDOM_STATE + class_index,
            shuffle=True,
        )
        validation_records, test_records = train_test_split(
            remaining,
            train_size=VALIDATION_PER_CLASS,
            random_state=RANDOM_STATE + 100 + class_index,
            shuffle=True,
        )
        splits["train"].extend(train_records)
        splits["validation"].extend(validation_records)
        splits["test"].extend(test_records)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, split_records in splits.items():
        output_path = OUTPUT_DIR / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=("image_path", "label"))
            writer.writeheader()
            writer.writerows(sorted(split_records, key=lambda row: row["image_path"]))

    print("\nEXACT STRATIFIED DATA SPLIT")
    print(f"Random state base: {RANDOM_STATE}")
    print("-" * 58)
    print(f"{'Class':<12}{'Train':>10}{'Validation':>14}{'Test':>10}")
    for label in CLASSES:
        print(
            f"{label:<12}"
            f"{sum(r['label'] == label for r in splits['train']):>10}"
            f"{sum(r['label'] == label for r in splits['validation']):>14}"
            f"{sum(r['label'] == label for r in splits['test']):>10}"
        )
    print("-" * 58)
    for split_name, split_records in splits.items():
        print(f"{split_name.capitalize():<12}{len(split_records):>10}")

    all_paths = [
        record["image_path"]
        for split_records in splits.values()
        for record in split_records
    ]
    if len(all_paths) != len(set(all_paths)):
        raise RuntimeError("Data leakage detected: an image appears in multiple splits.")

    print("\nLeakage check: PASS (no image appears in multiple splits)")
    print(f"CSV manifests saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
