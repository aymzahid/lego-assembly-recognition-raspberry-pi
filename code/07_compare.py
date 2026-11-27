import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold
from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.neural_network import MLPClassifier

from importlib import import_module

FEATURE_NAMES = import_module("06_features").FEATURE_NAMES

df = pd.read_csv("results/train_features.csv")

X = df[FEATURE_NAMES].to_numpy()
y = df["state"].to_numpy()
groups = df["cycle"].to_numpy()

models = {
    "MLP": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="lbfgs",
            max_iter=2000,
            random_state=42
        )
    ),
    "Baseline": DummyClassifier(
        strategy="most_frequent"
    ),
    "kNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

cv = GroupKFold(n_splits=5)

rows = []

print("Dataset shape:", X.shape)
print("Independent cycles:", len(np.unique(groups)))

for name, model in models.items():

    scores = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        scoring=["accuracy", "f1_macro"]
    )

    accuracy = scores["test_accuracy"] * 100
    f1 = scores["test_f1_macro"] * 100

    print(f"\n{name}")
    print("Fold accuracies:", accuracy.round(2))
    print(f"Mean accuracy: {accuracy.mean():.2f}%")
    print(f"Accuracy std: {accuracy.std():.2f}%")
    print(f"Macro F1: {f1.mean():.2f}%")

    rows.append({
        "Classifier": name,
        "Accuracy_percent": accuracy.mean(),
        "Accuracy_std": accuracy.std(),
        "Macro_F1_percent": f1.mean(),
        "Macro_F1_std": f1.std()
    })

results = pd.DataFrame(rows)

results.to_csv(
    "results/classifier_comparison.csv",
    index=False
)

print("\nClassifier comparison:")
print(results.round(2).to_string(index=False))

print("\nSaved: results/classifier_comparison.csv")
