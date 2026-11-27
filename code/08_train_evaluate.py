import cv2
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from importlib import import_module

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

module = import_module("06_features")
extract_features = module.extract_features
FEATURE_NAMES = module.FEATURE_NAMES

STATES = ["empty", "stage1", "stage2", "stage3", "invalid"]

df = pd.read_csv("results/train_features.csv")

X = df[FEATURE_NAMES].to_numpy()
y = df["state"].to_numpy()

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

start = time.perf_counter()
model.fit(X, y)
training_time = time.perf_counter() - start

joblib.dump({
    "model": model,
    "feature_names": FEATURE_NAMES,
    "states": STATES,
    "resolution": (640, 480)
}, "results/model.joblib")

print("Model saved.")
print(f"Training time: {training_time:.3f}s")

summary = []

for split in ["test", "robustness"]:

    rows = []

    for path in sorted(
        Path(f"data/{split}").glob("*/*.jpg")
    ):
        img = cv2.imread(str(path))

        start = time.perf_counter()
        features = extract_features(img)
        feature_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        prediction = model.predict(
            features.reshape(1, -1)
        )[0]
        prediction_ms = (time.perf_counter() - start) * 1000

        rows.append({
            "Image": str(path),
            "Actual": path.parent.name,
            "Predicted": prediction,
            "Correct": path.parent.name == prediction,
            "Feature_ms": feature_ms,
            "Prediction_ms": prediction_ms
        })

    results = pd.DataFrame(rows)

    actual = results["Actual"]
    predicted = results["Predicted"]

    accuracy = accuracy_score(actual, predicted)
    f1 = f1_score(actual, predicted, average="macro")

    cm = confusion_matrix(
        actual, predicted, labels=STATES
    )

    print(f"\n=== {split.upper()} ===")
    print("Images:", len(results))
    print(f"Accuracy: {accuracy*100:.2f}%")
    print(f"Macro F1: {f1*100:.2f}%")

    print("\nConfusion matrix:")
    print(cm)

    feature_ms = results["Feature_ms"].mean()
    prediction_ms = results["Prediction_ms"].mean()

    print(f"Feature extraction: {feature_ms:.2f} ms")
    print(f"Prediction: {prediction_ms:.2f} ms")
    print(f"Total processing: {feature_ms+prediction_ms:.2f} ms")

    failures = results[~results["Correct"]]

    print("\nMisclassified images:")

    if failures.empty:
        print("None")
    else:
        print(failures.to_string(index=False))

    results.to_csv(
        f"results/{split}_predictions.csv",
        index=False
    )

    fig, ax = plt.subplots(figsize=(7,6))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=STATES
    ).plot(ax=ax, cmap="Blues", colorbar=False)

    ax.set_title(
        f"{split.capitalize()} - Accuracy {accuracy*100:.2f}%"
    )

    plt.tight_layout()
    plt.savefig(
        f"results/{split}_confusion.png",
        dpi=200
    )
    plt.close()

    summary.append({
        "Dataset": split,
        "Images": len(results),
        "Accuracy_percent": accuracy * 100,
        "Macro_F1_percent": f1 * 100,
        "Feature_ms": feature_ms,
        "Prediction_ms": prediction_ms,
        "Total_processing_ms": feature_ms + prediction_ms
    })

importance = pd.DataFrame({
    "Feature": FEATURE_NAMES,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

plt.figure(figsize=(9,6))
plt.barh(importance["Feature"], importance["Importance"])
plt.gca().invert_yaxis()
plt.xlabel("Random Forest feature importance")
plt.title("Feature importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=200)
plt.close()

print("\n=== FEATURE IMPORTANCE ===")
print(importance.round(4).to_string(index=False))

summary = pd.DataFrame(summary)
summary.to_csv("results/final_evaluation.csv", index=False)

print("\n=== FINAL SUMMARY ===")
print(summary.round(2).to_string(index=False))

print("\nEvaluation complete.")
