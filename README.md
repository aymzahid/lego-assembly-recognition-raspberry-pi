# LEGO Assembly Recognition (Raspberry Pi + Camera)

Recognises the build stage of a small LEGO assembly from a side-view photo taken by a Raspberry Pi camera. A state machine checks whether the stages are built **in the right order** and rejects an invalid build. Everything runs on the Pi; each capture is triggered from an SSH terminal.

Assignment 3 of *Pervasive Computing: Design and Development* (JKU Linz, 2026W).
Team: Zahid Khan, Dara Forouzen.

## States

| State | What the camera sees |
|---|---|
| `empty` | background only |
| `stage1` | green base brick |
| `stage2` | green base + pink brick on top |
| `stage3` | complete pyramid: orange brick centred on top |
| `invalid` | same bricks as stage 3, but the orange brick is shifted left or right (near miss) |

**Sequence:** `empty → stage1 → stage2 → stage3`

## Results

| | |
|---|---|
| Setup | Camera Module 3 NoIR, fixed side view, white table, plain cardboard backdrop, 640 × 480 stills |
| Images | 25 per state: 15 training, 5 test (separate session), 5 second-person (125 in total) |
| Method | HSV colour segmentation → 15 shape features → Random Forest (100 trees) |
| **Test accuracy** | **100 %** (25/25), second person 100 % (25/25) |
| Timing | capture 42 ms; feature extraction 16 ms + prediction 11 ms offline; about 66 ms live processing |

**How an image becomes a decision:**
1. Rotate 180°, then convert BGR to HSV.
2. Make a colour mask for green, pink and orange, and clean it with morphological opening and closing.
3. Compute 15 features: 3 colour areas, the width and height of each brick (6), the overall width and height (2), and 4 relative position offsets.

Colour alone cannot separate `stage3` from `invalid` (same bricks), so the **position offsets** matter. The most important features were the overall height (13.2 %) and the orange–pink horizontal offset (11.5 %).

**Classifier comparison** (5-fold, grouped by build cycle): dummy baseline 20 %; k-NN (k = 3), Random Forest and MLP (32, 16) all 100 %. Random Forest was chosen because it needs no scaling and reports feature importance.

## Live sequence logic

Each press of **Enter** captures one still and classifies it. Then:
- `empty` resets the progress
- the next correct stage advances the progress
- the same stage again does not advance it
- a skipped or wrong stage is rejected, and the progress is kept
- `invalid` is reported and rejected, and the progress is kept
- reaching `stage3` in order prints that the sequence is complete

Four complete sequences were demonstrated live, and invalid offsets of one and two studs were rejected.

## Project layout

```
code/
  01_pilot.py               take one test image per state                          (Pi)
  02_collect.py             guided collection for train / test / robustness        (Pi)
  03_verify.py              check every image (count, readable, resolution)
  04_color_analysis.py      HSV histograms to choose the colour ranges
  05_segmentation.py        colour masks (used by all later steps)
  06_features.py            the 15 features
  07_compare.py             dummy vs k-NN vs Random Forest vs MLP, grouped CV
  07_compare_original.py    earlier version without the MLP
  08_train_evaluate.py      train the final model, test + second-person evaluation, timing
  09_live_sequence.py       capture on Enter, classify, sequence state machine      (Pi)
data/<train|test|robustness>/<state>/cycle_NN.jpg
pilot/, pilot_backup_*/     first test images (including the blurry ones before the focus fix)
results/                    confusion matrices, feature importance, timings, model.joblib, live logs
report/A3_LEGO_Report.pdf
```

## Run it

Run every script **from the project folder** (not from inside `code/`), because the paths are relative to it:

```bash
pip install -r requirements.txt

# offline, on the Pi or a laptop
python code/03_verify.py
python code/07_compare.py
python code/08_train_evaluate.py      # writes results/model.joblib + confusion matrices

# on the Pi only (needs the camera)
python code/09_live_sequence.py       # Enter = capture, q = quit
```

`picamera2` and `libcamera` are only available on the Raspberry Pi (install them with `sudo apt install python3-picamera2`). The capture scripts (marked "Pi" above) need them; all the others also run on a laptop.
