"""Train a compact CPU-friendly CNN on original and CLAHE NEU-CLS images."""
import csv
import random
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "results" / "splits"
RESULT_DIR = ROOT / "results" / "cnn"
MODEL_DIR = ROOT / "results" / "models"

CLASSES = ("Cr", "In", "Pa", "PS", "RS", "Sc")
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 6
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0  # Safe default for Windows.


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_manifest(split_name):
    path = SPLIT_DIR / f"{split_name}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run python src/create_splits.py first."
        )
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def apply_clahe(image):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


class NEUDataset(Dataset):
    def __init__(self, records, use_clahe=False):
        self.records = records
        self.use_clahe = use_clahe

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image_path = ROOT / Path(record["image_path"])
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        if self.use_clahe:
            image = apply_clahe(image)

        # Convert grayscale image to a normalized [1, H, W] float tensor.
        image = image.astype(np.float32) / 255.0
        image = np.expand_dims(image, axis=0)
        tensor = torch.from_numpy(image)
        label = CLASS_TO_INDEX[record["label"]]
        return tensor, label


class SmallCNN(nn.Module):
    def __init__(self, number_of_classes=len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, number_of_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def calculate_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


def evaluate_loss_and_f1(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())

    average_loss = total_loss / len(loader.dataset)
    metrics = calculate_metrics(all_labels, all_predictions)
    return average_loss, metrics


def predict(model, loader, device):
    model.eval()
    labels_all = []
    predictions_all = []
    start = time.perf_counter()

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions_all.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            labels_all.extend(labels.numpy().tolist())

    elapsed = time.perf_counter() - start
    return labels_all, predictions_all, elapsed


def run_experiment(variant, use_clahe, train_records, validation_records, test_records, seed=SEED):
    print(f"\n{'=' * 64}\nCNN | {variant.upper()}\n{'=' * 64}")
    device = torch.device("cpu")
    set_seed(seed)

    train_loader = DataLoader(
        NEUDataset(train_records, use_clahe),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )
    validation_loader = DataLoader(
        NEUDataset(validation_records, use_clahe),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    test_loader = DataLoader(
        NEUDataset(test_records, use_clahe),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    best_validation_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = MODEL_DIR / f"cnn_{variant}_seed{seed}.pt"
    training_start = time.perf_counter()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        validation_loss, validation_metrics = evaluate_loss_and_f1(
            model, validation_loader, criterion, device
        )
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["f1_macro"],
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={validation_loss:.4f} | "
            f"val_accuracy={validation_metrics['accuracy']:.4f} | "
            f"val_macro_f1={validation_metrics['f1_macro']:.4f}"
        )

        if validation_metrics["f1_macro"] > best_validation_f1:
            best_validation_f1 = validation_metrics["f1_macro"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping: no validation F1 improvement for {PATIENCE} epochs.")
            break

    training_time = time.perf_counter() - training_start

    # Restore the checkpoint selected using validation macro-F1.
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))

    validation_loss, validation_metrics = evaluate_loss_and_f1(
        model, validation_loader, criterion, device
    )
    test_labels, test_predictions, prediction_time = predict(
        model, test_loader, device
    )
    test_metrics = calculate_metrics(test_labels, test_predictions)

    print(f"\nBest epoch (validation macro-F1): {best_epoch}")
    print(f"Best validation macro-F1: {best_validation_f1:.4f}")
    print("Restored-checkpoint validation metrics:")
    for name, value in validation_metrics.items():
        print(f"  {name}: {value:.4f}")
    print("Test metrics:")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.4f}")
    print(f"Training time (s): {training_time:.2f}")
    print(f"Test prediction time (s): {prediction_time:.4f}")

    display = ConfusionMatrixDisplay.from_predictions(
        test_labels,
        test_predictions,
        labels=list(range(len(CLASSES))),
        display_labels=list(CLASSES),
        xticks_rotation="vertical",
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title(f"CNN ({variant}, seed={seed}) - Test")
    display.figure_.tight_layout()
    display.figure_.savefig(RESULT_DIR / f"confusion_matrix_{variant}_seed{seed}.png", dpi=160)
    plt.close(display.figure_)

    history_path = RESULT_DIR / f"training_history_{variant}_seed{seed}.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    return {
        "variant": variant,
        "best_epoch": best_epoch,
        "validation_accuracy": validation_metrics["accuracy"],
        "validation_precision_macro": validation_metrics["precision_macro"],
        "validation_recall_macro": validation_metrics["recall_macro"],
        "validation_f1_macro": validation_metrics["f1_macro"],
        "test_accuracy": test_metrics["accuracy"],
        "test_precision_macro": test_metrics["precision_macro"],
        "test_recall_macro": test_metrics["recall_macro"],
        "test_f1_macro": test_metrics["f1_macro"],
        "training_time_seconds": training_time,
        "test_prediction_time_seconds": prediction_time,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "seed": seed,
    }


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_records = read_manifest("train")
    validation_records = read_manifest("validation")
    test_records = read_manifest("test")

    print(f"Device: CPU")
    print(f"PyTorch: {torch.__version__}")
    print(
        f"Samples: train={len(train_records)}, "
        f"validation={len(validation_records)}, test={len(test_records)}"
    )

    results = []
    for variant, use_clahe in (("original", False), ("clahe", True)):
        results.append(
            run_experiment(
                variant,
                use_clahe,
                train_records,
                validation_records,
                test_records,
            )
        )

    output_path = RESULT_DIR / "metrics.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nCNN metrics saved to: {output_path}")
    print(f"Confusion matrices and training histories saved in: {RESULT_DIR}")
    print(f"Best model checkpoints saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
