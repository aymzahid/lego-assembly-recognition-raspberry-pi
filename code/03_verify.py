from pathlib import Path
import cv2
import pandas as pd

states = ["empty", "stage1", "stage2", "stage3", "invalid"]
splits = {"train": 15, "test": 5, "robustness": 5}

rows = []
errors = []

for split, expected in splits.items():
    for state in states:
        files = sorted(
            (Path("data") / split / state).glob("*.jpg")
        )

        valid = 0

        for path in files:
            img = cv2.imread(str(path))

            if img is None:
                errors.append(f"Unreadable: {path}")
            elif img.shape != (480, 640, 3):
                errors.append(f"Wrong resolution: {path}")
            else:
                valid += 1

        if len(files) != expected:
            errors.append(f"Wrong count: {split}/{state}")

        rows.append({
            "Dataset": split,
            "State": state,
            "Expected": expected,
            "Found": len(files),
            "Valid": valid
        })

df = pd.DataFrame(rows)
print(df.to_string(index=False))

df.to_csv("results/dataset_verification.csv", index=False)

print("\nTotal images:", df["Found"].sum())
print("Valid images:", df["Valid"].sum())
print("Errors:", len(errors))

for error in errors:
    print(error)
