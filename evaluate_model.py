
import argparse
import csv
import time
from pathlib import Path

import requests
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "test_data" / "test_manifest.csv"
REPORTS = ROOT / "reports"
API_URL = "http://127.0.0.1:5000/api/predict"


def evaluate(dataset):
    REPORTS.mkdir(exist_ok=True)

    with open(MANIFEST, newline="", encoding="utf-8") as f:
        rows = [
            row for row in csv.DictReader(f)
            if row["dataset"] == dataset
        ]

    if not rows:
        print(f"No images found for dataset: {dataset}")
        return

    y_true = []
    y_pred = []
    predictions = []

    session = requests.Session()

    print(f"Evaluating {len(rows)} images from {dataset}...")

    for index, row in enumerate(rows, start=1):
        image_path = ROOT / "test_data" / row["file"]

        try:
            with open(image_path, "rb") as image:
                response = session.post(
                    API_URL,
                    files={"image": (image_path.name, image)},
                    timeout=60
                )

            response.raise_for_status()
            result = response.json()

            if not result.get("success"):
                raise ValueError(result.get("error", "Prediction failed"))

            actual = row["label"]
            predicted = result["class_name"]

            y_true.append(actual)
            y_pred.append(predicted)

            predictions.append({
                "file": row["file"],
                "actual": actual,
                "predicted": predicted,
                "confidence_percent": result["confidence_percent"],
                "correct": actual == predicted
            })

        except Exception as error:
            print(f"Error on {image_path.name}: {error}")

        if index % 10 == 0 or index == len(rows):
            print(f"Progress: {index}/{len(rows)}")

    if not y_true:
        print("No successful predictions. Check that Flask is running.")
        return

    labels = sorted(set(y_true) | set(y_pred))
    accuracy = accuracy_score(y_true, y_pred)

    print("\nDataset:", dataset)
    print("Successful predictions:", len(y_true))
    print(f"Accuracy: {accuracy * 100:.2f}%")

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0
    )

    print("\nClassification Report:\n")
    print(report)

    prefix = REPORTS / dataset

    with open(f"{prefix}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
        writer.writeheader()
        writer.writerows(predictions)

    with open(f"{prefix}_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    with open(f"{prefix}_confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted"] + labels)
        for label, values in zip(labels, matrix):
            writer.writerow([label] + values.tolist())

    print(f"\nReports saved in: {REPORTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["plantdoc_test", "plantvillage_test"],
        default="plantdoc_test"
    )
    args = parser.parse_args()

    evaluate(args.dataset)
