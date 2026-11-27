import cv2
import time
import csv
import joblib

from datetime import datetime
from pathlib import Path
from picamera2 import Picamera2
from libcamera import controls
from importlib import import_module

module = import_module("06_features")
extract_features = module.extract_features

saved = joblib.load("results/model.joblib")
model = saved["model"]

assert saved["feature_names"] == module.FEATURE_NAMES

sequence = ["empty", "stage1", "stage2", "stage3"]

progress = -1
completed = 0

session = datetime.now().strftime("%Y%m%d_%H%M%S")
folder = Path("results/live") / session
folder.mkdir(parents=True, exist_ok=True)

camera = Picamera2()

config = camera.create_still_configuration(
    main={"size": (640, 480)}
)

camera.configure(config)

camera.set_controls({
    "AfMode": controls.AfModeEnum.Continuous
})

camera.start()
time.sleep(3)

print("\n=== LIVE LEGO RECOGNITION ===")
print("Press ENTER to capture and classify.")
print("Type q to quit.")
print("Start with an empty workspace.")

capture_number = 0

try:
    while True:

        command = input("\nCapture [ENTER/q]: ").strip()

        if command.lower() == "q":
            break

        if command:
            continue

        capture_number += 1

        path = folder / f"capture_{capture_number:03d}.jpg"

        time.sleep(2)

        start = time.perf_counter()

        camera.capture_file(str(path))

        capture_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        img = cv2.imread(str(path))
        features = extract_features(img)

        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        processing_ms = (
            time.perf_counter() - start
        ) * 1000

        if prediction == "empty":
            progress = 0
            status = "RESET - Ready for Stage 1"

        elif prediction == "invalid":
            status = "REJECTED - Invalid assembly"

        elif progress < 0:
            status = "REJECTED - Start with empty"

        elif prediction == sequence[progress]:
            status = "REPEATED - No advancement"

        elif (
            progress < 3
            and prediction == sequence[progress + 1]
        ):
            progress += 1

            if progress == 3:
                completed += 1
                status = "ASSEMBLY COMPLETE"
            else:
                status = "ACCEPTED - Correct next stage"

        else:
            status = "REJECTED - Wrong order"

        current = (
            sequence[progress]
            if progress >= 0
            else "not_started"
        )

        expected = (
            sequence[progress + 1]
            if progress < 3
            else "empty"
        )

        print("-" * 45)
        print("Prediction:", prediction.upper())
        print("Status:", status)
        print("Accepted stage:", current)
        print("Expected next:", expected)
        print("Completed assemblies:", completed)
        print(f"Capture: {capture_ms:.2f} ms")
        print(f"Processing: {processing_ms:.2f} ms")
        print(f"Total: {capture_ms+processing_ms:.2f} ms")
        print("-" * 45)

        with open(folder / "sequence_log.csv",
                  "a", newline="") as f:

            writer = csv.writer(f)

            if f.tell() == 0:
                writer.writerow([
                    "Capture", "Prediction", "Status",
                    "Accepted_stage", "Expected_next",
                    "Completed", "Capture_ms",
                    "Processing_ms"
                ])

            writer.writerow([
                capture_number, prediction, status,
                current, expected, completed,
                capture_ms, processing_ms
            ])

except KeyboardInterrupt:
    print("\nStopped.")

finally:
    camera.stop()
    camera.close()

print("Completed assemblies:", completed)
print("Live results saved:", folder)
