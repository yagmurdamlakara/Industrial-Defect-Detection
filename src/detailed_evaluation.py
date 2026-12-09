"""Generate per-class test reports and numeric confusion matrices for all four models."""
import csv
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from skimage.feature import hog
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from cnn_model import (
    CLASSES,
    CLASS_TO_INDEX,
    ROOT,
    SPLIT_DIR,
    MODEL_DIR,
    RESULT_DIR as CNN_RESULT_DIR,
    NEUDataset,
    SmallCNN,
    read_manifest,
)

RESULT_DIR = ROOT / "results" / "detailed_evaluation"
HOG_PARAMETERS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}


def load_hog_features(records, use_clahe):
    features = []
    labels = []
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    for record in records:
        path = ROOT / Path(record["image_path"])
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        if use_clahe:
            image = clahe.apply(image)
        features.append(hog(image, **HOG_PARAMETERS))
        labels.append(CLASS_TO_INDEX[record["label"]])

    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def write_classification_report(name, y_true, y_pred):
    # SVM outputs string labels (e.g. "Cr"), while CNN outputs numeric indices.
    # Normalize both to the same class-name representation before computing metrics.
    def normalize_label(label):
        if isinstance(label, (int, np.integer)):
            return CLASSES[int(label)]
        return str(label)

    y_true = [normalize_label(label) for label in y_true]
    y_pred = [normalize_label(label) for label in y_pred]

    report = classification_report(
        y_true,
        y_pred,
        labels=list(CLASSES),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )

    report_path = RESULT_DIR / f"classification_report_{name}.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("class", "precision", "recall", "f1-score", "support"),
        )
        writer.writeheader()
        for class_name in CLASSES:
            row = report[class_name]
            writer.writerow({
                "class": class_name,
                "precision": row["precision"],
                "recall": row["recall"],
                "f1-score": row["f1-score"],
                "support": row["support"],
            })

    matrix = confusion_matrix(y_true, y_pred, labels=list(CLASSES))
    matrix_path = RESULT_DIR / f"confusion_matrix_{name}.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *CLASSES])
        for class_name, row in zip(CLASSES, matrix):
            writer.writerow([class_name, *row])

    print(f"\\n{name.upper()}")
    print(f"{'Class':<8}{'Precision':>12}{'Recall':>12}{'F1':>12}{'Support':>12}")
    for class_name in CLASSES:
        row = report[class_name]
        print(
            f"{class_name:<8}{row['precision']:>12.4f}"
            f"{row['recall']:>12.4f}{row['f1-score']:>12.4f}"
            f"{int(row['support']):>12}"
        )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    print(f"Saved: {report_path}")
    print(f"Saved: {matrix_path}")


def evaluate_svm(test_records, variant, use_clahe):
    model_path = MODEL_DIR / f"hog_svm_{variant}.joblib"
    model = joblib.load(model_path)
    features, labels = load_hog_features(test_records, use_clahe)
    predictions = model.predict(features)
    write_classification_report(f"hog_svm_{variant}", labels, predictions)


def evaluate_cnn(test_records, variant, use_clahe):
    # cnn_model.py now saves seed=42 checkpoints as cnn_<variant>_seed42.pt;
    # older runs saved them as cnn_<variant>.pt. Use whichever exists.
    checkpoint = MODEL_DIR / f"cnn_{variant}_seed42.pt"
    if not checkpoint.exists():
        checkpoint = MODEL_DIR / f"cnn_{variant}.pt"
    model = SmallCNN()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model.eval()

    loader = DataLoader(
        NEUDataset(test_records, use_clahe),
        batch_size=32,
        shuffle=False,
        num_workers=0,
    )
    labels = []
    predictions = []

    with torch.no_grad():
        for images, batch_labels in loader:
            logits = model(images)
            predictions.extend(logits.argmax(dim=1).numpy().tolist())
            labels.extend(batch_labels.numpy().tolist())

    write_classification_report(f"cnn_{variant}", labels, predictions)


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    test_records = read_manifest("test")

    evaluate_svm(test_records, "original", False)
    evaluate_svm(test_records, "clahe", True)
    evaluate_cnn(test_records, "original", False)
    evaluate_cnn(test_records, "clahe", True)

    print(f"\nDetailed evaluation files saved in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
