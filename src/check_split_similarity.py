"""Check exact and perceptually similar images between train and test, within each class."""
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "results" / "splits"
PHASH_THRESHOLD = 6


def read_manifest(name):
    with (SPLIT_DIR / f"{name}.csv").open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_image(record):
    path = ROOT / Path(record["image_path"])
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read: {path}")
    return image


def image_hashes(image):
    exact = hashlib.sha256(image.tobytes()).hexdigest()

    # 64-bit perceptual hash: resize, DCT, then threshold low-frequency coefficients.
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_frequency = dct[:8, :8].flatten()
    median = np.median(low_frequency[1:])  # exclude the DC coefficient
    bits = low_frequency > median
    phash = 0
    for bit in bits:
        phash = (phash << 1) | int(bit)

    return exact, phash


def main():
    train = read_manifest("train")
    test = read_manifest("test")

    train_by_class = {}
    for record in train:
        exact, phash = image_hashes(load_image(record))
        train_by_class.setdefault(record["label"], []).append((record, exact, phash))

    exact_matches = []
    near_matches = []
    comparisons_by_class = {}

    for test_record in test:
        exact, test_hash = image_hashes(load_image(test_record))
        label = test_record["label"]
        candidates = train_by_class.get(label, [])
        comparisons_by_class[label] = comparisons_by_class.get(label, 0) + len(candidates)

        for train_record, train_exact, train_hash in candidates:
            if train_exact == exact:
                exact_matches.append((train_record, test_record))
                continue

            distance = (train_hash ^ test_hash).bit_count()
            if distance <= PHASH_THRESHOLD:
                near_matches.append((distance, train_record, test_record))

    print("TRAIN-TEST SAME-CLASS IMAGE SIMILARITY CHECK")
    print(f"Train images: {len(train)}")
    print(f"Test images: {len(test)}")
    print(f"Exact duplicate pairs: {len(exact_matches)}")
    print(f"Near-duplicate candidates (pHash distance <= {PHASH_THRESHOLD}/64 bits): {len(near_matches)}")

    print("\nComparisons by class:")
    for label in sorted(comparisons_by_class):
        print(f"  {label}: {comparisons_by_class[label]}")

    if exact_matches:
        print("\nExact duplicate examples:")
        for a, b in exact_matches[:10]:
            print(f"  {a['image_path']} <-> {b['image_path']}")

    if near_matches:
        print("\nClosest near-duplicate candidates:")
        for distance, a, b in sorted(near_matches, key=lambda item: item[0])[:20]:
            print(f"  distance={distance}/64: {a['image_path']} <-> {b['image_path']}")

    print("\nNote: pHash candidates are not proof of leakage; inspect any reported pairs visually.")
    if not exact_matches and not near_matches:
        print("No exact duplicates or close same-class pHash candidates found.")


if __name__ == "__main__":
    main()
