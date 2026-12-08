"""Train and evaluate HOG + SVM on original and CLAHE-enhanced NEU-CLS images."""
import csv
import time
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "results" / "splits"
RESULT_DIR = ROOT / "results" / "classical"
MODEL_DIR = ROOT / "results" / "models"
CLASSES = ("Cr", "In", "Pa", "PS", "RS", "Sc")

HOG_PARAMETERS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
SVM_PARAMETERS = {"kernel": "rbf", "C": 10, "gamma": "scale"}


def read_manifest(split_name):
    manifest = SPLIT_DIR / f"{split_name}.csv"
    if not manifest.exists():
        raise FileNotFoundError(
            f"{manifest} not found. Run python src/create_splits.py first."
        )
    with manifest.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def load_image(relative_path):
    path = ROOT / Path(relative_path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def preprocess(image, use_clahe):
    if not use_clahe:
        return image
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def extract_features(records, use_clahe, split_name):
    features = []
    labels = []
    start = time.perf_counter()

    for index, record in enumerate(records, start=1):
        image = load_image(record["image_path"])
        image = preprocess(image, use_clahe)
        descriptor = hog(image, **HOG_PARAMETERS)
        features.append(descriptor)
        labels.append(record["label"])

        if index % 300 == 0 or index == len(records):
            print(f"  {split_name}: {index}/{len(records)} images processed")

    elapsed = time.perf_counter() - start
    return np.asarray(features, dtype=np.float32), np.asarray(labels), elapsed


def calculate_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(CLASSES),
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def main():
    train_records = read_manifest("train")
    validation_records = read_manifest("validation")
    test_records = read_manifest("test")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []

    for variant, use_clahe in (("original", False), ("clahe", True)):
        print(f"\n{'=' * 60}\nHOG + SVM | {variant.upper()}\n{'=' * 60}")

        x_train, y_train, train_feature_time = extract_features(
            train_records, use_clahe, "train"
        )
        x_validation, y_validation, val_feature_time = extract_features(
            validation_records, use_clahe, "validation"
        )
        x_test, y_test, test_feature_time = extract_features(
            test_records, use_clahe, "test"
        )

        model = SVC(**SVM_PARAMETERS)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        training_time = time.perf_counter() - start

        for split_name, features, labels in (
            ("validation", x_validation, y_validation),
            ("test", x_test, y_test),
        ):
            start = time.perf_counter()
            predictions = model.predict(features)
            prediction_time = time.perf_counter() - start
            metrics = calculate_metrics(labels, predictions)

            result = {
                "variant": variant,
                "split": split_name,
                **metrics,
                "feature_extraction_time_seconds": (
                    train_feature_time if split_name == "validation"
                    else test_feature_time
                ),
                "training_time_seconds": training_time,
                "prediction_time_seconds": prediction_time,
                "hog_feature_count": int(x_train.shape[1]),
            }
            all_results.append(result)

            print(f"\n{split_name.capitalize()} metrics:")
            for name, value in metrics.items():
                print(f"  {name}: {value:.4f}")
            print(f"  prediction time (s): {prediction_time:.4f}")

            if split_name == "test":
                display = ConfusionMatrixDisplay.from_predictions(
                    labels,
                    predictions,
                    labels=list(CLASSES),
                    display_labels=list(CLASSES),
                    xticks_rotation="vertical",
                    cmap="Blues",
                    colorbar=False,
                )
                display.ax_.set_title(f"HOG + SVM ({variant}) - Test")
                display.figure_.tight_layout()
                display.figure_.savefig(
                    RESULT_DIR / f"confusion_matrix_{variant}.png", dpi=160
                )
                plt.close(display.figure_)

        joblib.dump(model, MODEL_DIR / f"hog_svm_{variant}.joblib")
        print(f"Model saved: results/models/hog_svm_{variant}.joblib")
        print(
            f"Feature extraction time (s): train={train_feature_time:.3f}, "
            f"validation={val_feature_time:.3f}, test={test_feature_time:.3f}"
        )
        print(f"Training time (s): {training_time:.3f}")

    metrics_path = RESULT_DIR / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nAll metrics saved to: {metrics_path}")
    print(f"Confusion matrices saved in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
