import cv2
import numpy as np
from pathlib import Path
import pandas as pd
from importlib import import_module

segment = import_module("05_segmentation").segment

COLORS = ["green", "pink", "orange"]

FEATURE_NAMES = (
    [f"{c}_area" for c in COLORS]
    + [f"{c}_width" for c in COLORS]
    + [f"{c}_height" for c in COLORS]
    + ["overall_width", "overall_height"]
    + ["dx_pink_green", "dx_orange_pink"]
    + ["dy_pink_green", "dy_orange_pink"]
)


def measure(mask):
    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(mask)
    )

    if n <= 1:
        return None

    i = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    x, y, w, h, area = stats[i]

    if area < 100:
        return None

    cx, cy = centers[i]

    return {
        "area": area,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "cx": cx,
        "cy": cy
    }


def offset(a, b, axis):
    if a is None or b is None:
        return 0.0

    if axis == "x":
        return abs(a["cx"] - b["cx"]) / b["w"]

    return (b["cy"] - a["cy"]) / b["h"]


def extract_features(img):
    img, masks = segment(img)
    H, W = img.shape[:2]

    objects = {
        c: measure(masks[c]) for c in COLORS
    }

    g = objects["green"]
    p = objects["pink"]
    o = objects["orange"]

    areas = [
        objects[c]["area"] / (H * W)
        if objects[c] else 0
        for c in COLORS
    ]

    widths = [
        objects[c]["w"] / W
        if objects[c] else 0
        for c in COLORS
    ]

    heights = [
        objects[c]["h"] / H
        if objects[c] else 0
        for c in COLORS
    ]

    present = [
        obj for obj in objects.values()
        if obj is not None
    ]

    if present:
        x1 = min(b["x"] for b in present)
        y1 = min(b["y"] for b in present)

        x2 = max(b["x"] + b["w"] for b in present)
        y2 = max(b["y"] + b["h"] for b in present)

        overall = [
            (x2 - x1) / W,
            (y2 - y1) / H
        ]
    else:
        overall = [0, 0]

    spatial = [
        offset(p, g, "x"),
        offset(o, p, "x"),
        offset(p, g, "y"),
        offset(o, p, "y")
    ]

    return np.array(
        areas + widths + heights + overall + spatial,
        dtype=float
    )


if __name__ == "__main__":
    rows = []

    for path in sorted(Path("data/train").glob("*/*.jpg")):
        img = cv2.imread(str(path))
        features = extract_features(img)

        row = {
            "state": path.parent.name,
            "cycle": path.stem
        }

        row.update(zip(FEATURE_NAMES, features))
        rows.append(row)

    df = pd.DataFrame(rows)

    df.to_csv("results/train_features.csv", index=False)

    print("Training images:", len(df))
    print("Features per image:", len(FEATURE_NAMES))

    columns = [
        "green_area",
        "pink_area",
        "orange_area",
        "dx_orange_pink"
    ]

    print("\nFeature summary:")
    print(
        df.groupby("state")[columns]
        .agg(["min", "mean", "max"])
        .round(4).to_string()
    )

    print("\nOrange-pink horizontal offset:")
    print(
        df[df["state"].isin(["stage3", "invalid"])]
        .pivot(
            index="cycle",
            columns="state",
            values="dx_orange_pink"
        ).round(4).to_string()
    )

    print("\nSaved: results/train_features.csv")
