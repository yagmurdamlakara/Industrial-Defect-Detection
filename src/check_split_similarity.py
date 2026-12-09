"""Check exact and perceptually similar images across train and test splits."""
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "results" / "splits"
HAMMING_THRESHOLD = 4


def read_manifest(name):
    path = SPLIT_DIR / f"{name}.csv"
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_image(record):
    path = ROOT / Path(record["image_path"])
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read: {path}")
    return image


def hashes(image):
    exact = hashlib.sha256(image.tobytes()).hexdigest()
    resized = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    bits = resized[:, 1:] > resized[:, :-1]
    dhash = 0
    for bit in bits.flatten():
        dhash = (dhash << 1) | int(bit)
    return exact, dhash


def main():
    train = read_manifest("train")
    test = read_manifest("test")

    train_data = []
    for record in train:
        exact, dhash = hashes(load_image(record))
        train_data.append((record, exact, dhash))

    exact_map = {}
    for record, exact, dhash in train_data:
        exact_map.setdefault(exact, []).append(record)

    exact_matches = []
    near_matches = []
    for test_record in test:
        exact, test_hash = hashes(load_image(test_record))

        for train_record in exact_map.get(exact, []):
            exact_matches.append((train_record, test_record))

        for train_record, train_exact, train_hash in train_data:
            if train_exact == exact:
                continue
            distance = (train_hash ^ test_hash).bit_count()
            if distance <= HAMMING_THRESHOLD:
                near_matches.append((distance, train_record, test_record))

    print("TRAIN-TEST IMAGE SIMILARITY CHECK")
    print(f"Train images: {len(train)}")
    print(f"Test images: {len(test)}")
    print(f"Exact duplicate pairs: {len(exact_matches)}")
    print(f"Near-duplicate candidates (dHash distance <= {HAMMING_THRESHOLD}): {len(near_matches)}")

    if exact_matches:
        print("\nExact duplicate examples:")
        for a, b in exact_matches[:10]:
            print(f"  {a['image_path']} <-> {b['image_path']}")

    if near_matches:
        print("\nNear-duplicate candidate examples:")
        for distance, a, b in sorted(near_matches, key=lambda item: item[0])[:20]:
            print(f"  distance={distance}: {a['image_path']} <-> {b['image_path']}")

    print("\nNote: dHash matches are candidates, not proof; visually inspect them.")
    if not exact_matches and not near_matches:
        print("No exact duplicates or very-similar dHash candidates found.")


if __name__ == "__main__":
    main()
