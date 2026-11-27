import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def segment(img):
    img = cv2.rotate(img, cv2.ROTATE_180)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    green = cv2.inRange(hsv, (40,80,50), (65,255,255))
    pink = cv2.inRange(hsv, (145,80,50), (165,255,255))

    orange1 = cv2.inRange(hsv, (0,80,50), (10,255,255))
    orange2 = cv2.inRange(hsv, (170,80,50), (179,255,255))
    orange = cv2.bitwise_or(orange1, orange2)

    masks = {
        "green": green,
        "pink": pink,
        "orange": orange
    }

    kernel = np.ones((3,3), np.uint8)

    for name in masks:
        mask = masks[name]

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel
        )

        masks[name] = mask

    return img, masks


if __name__ == "__main__":
    states = ["empty", "stage1", "stage2", "stage3", "invalid"]

    fig, axes = plt.subplots(5, 4, figsize=(12,15))

    for i, state in enumerate(states):
        path = f"data/train/{state}/cycle_01.jpg"
        img = cv2.imread(path)

        img, masks = segment(img)

        axes[i,0].imshow(
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        )
        axes[i,0].set_title(state)

        print(f"\n{state}:")

        for j, (name, mask) in enumerate(masks.items(), 1):
            axes[i,j].imshow(mask, cmap="gray", vmin=0, vmax=255)
            axes[i,j].set_title(name)

            area = cv2.countNonZero(mask)
            print(f"  {name}: {area} pixels")

        for ax in axes[i]:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/segmentation.png", dpi=150)
    plt.close()

    print("\nSaved: results/segmentation.png")
