"""Repeat original and CLAHE CNN experiments with multiple seeds."""
import csv
from pathlib import Path

import numpy as np

from cnn_model import MODEL_DIR, RESULT_DIR, read_manifest, run_experiment

SEEDS = (11, 22, 33, 44, 55)
METRICS = (
    "test_accuracy",
    "test_precision_macro",
    "test_recall_macro",
    "test_f1_macro",
)


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_records = read_manifest("train")
    validation_records = read_manifest("validation")
    test_records = read_manifest("test")

    print("MULTI-SEED CNN EVALUATION")
    print(f"Seeds: {SEEDS}")
    print(
        f"Samples: train={len(train_records)}, "
        f"validation={len(validation_records)}, test={len(test_records)}"
    )
    print("This runs 10 CPU trainings (2 variants x 5 seeds).")

    results = []
    for seed in SEEDS:
        for variant, use_clahe in (("original", False), ("clahe", True)):
            result = run_experiment(
                variant,
                use_clahe,
                train_records,
                validation_records,
                test_records,
                seed=seed,
            )
            results.append(result)

    metrics_path = RESULT_DIR / "multi_seed_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = []
    for variant in ("original", "clahe"):
        subset = [row for row in results if row["variant"] == variant]
        for metric in METRICS:
            values = np.asarray([row[metric] for row in subset], dtype=float)
            summary.append({
                "variant": variant,
                "metric": metric,
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)),
            })

    summary_path = RESULT_DIR / "multi_seed_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("variant", "metric", "mean", "std")
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nMEAN +/- STD (5 SEEDS)")
    for variant in ("original", "clahe"):
        print(f"\n{variant.upper()}")
        for row in summary:
            if row["variant"] == variant:
                print(
                    f"  {row['metric']}: "
                    f"{row['mean']:.4f} +/- {row['std']:.4f}"
                )

    print(f"\nPer-run results: {metrics_path}")
    print(f"Summary: {summary_path}")
    print("Original seed-42 checkpoints and results were not overwritten.")


if __name__ == "__main__":
    main()
