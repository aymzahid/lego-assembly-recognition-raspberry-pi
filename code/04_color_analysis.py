import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

img = cv2.imread("data/train/stage3/cycle_01.jpg")
img = cv2.rotate(img, cv2.ROTATE_180)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h, s, v = cv2.split(hsv)

mask = (s > 80) & (v > 50)
hist = np.bincount(h[mask], minlength=180)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
axes[0].set_title("Training image - Stage 3")

axes[1].plot(np.arange(180), hist)
axes[1].set_title("Hue distribution")
axes[1].set_xlabel("Hue")
axes[1].set_ylabel("Pixel count")
axes[1].set_xlim(0, 179)
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("results/color_analysis.png", dpi=150)
plt.close()

print("Image shape:", img.shape)

for start in range(0, 180, 10):
    count = hist[start:start+10].sum()
    print(f"Hue {start:3d}-{start+9:3d}: {count:6d} pixels")

print("Saved: results/color_analysis.png")
