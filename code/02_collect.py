from picamera2 import Picamera2
from libcamera import controls
from pathlib import Path
import time
import csv

states = ["empty", "stage1", "stage2", "stage3", "invalid"]
counts = {"train": 15, "test": 5, "robustness": 5}

split = input("Dataset (train/test/robustness): ").strip()

if split not in counts:
    raise ValueError("Invalid dataset")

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

try:
    for cycle in range(1, counts[split] + 1):
        print(f"\n=== Cycle {cycle}/{counts[split]} ===")

        for state in states:
            folder = Path("data") / split / state
            folder.mkdir(parents=True, exist_ok=True)

            path = folder / f"cycle_{cycle:02d}.jpg"

            if path.exists():
                print(f"Skipping existing {path}")
                continue

            instruction = state

            if state == "invalid":
                direction = "LEFT" if cycle % 2 else "RIGHT"
                instruction += f" - shift orange {direction}"

            input(f"Prepare {instruction}, press ENTER: ")
            time.sleep(2)

            start = time.perf_counter()
            camera.capture_file(str(path))
            elapsed = time.perf_counter() - start

            with open("results/capture_times.csv", "a",
                      newline="") as f:
                writer = csv.writer(f)

                if f.tell() == 0:
                    writer.writerow([
                        "Dataset", "Cycle", "State",
                        "Capture_seconds"
                    ])

                writer.writerow([
                    split, cycle, state, elapsed
                ])

            print(f"Saved: {path} | {elapsed:.3f}s")

        print("Cycle complete. Disassemble all bricks.")

finally:
    camera.stop()
    camera.close()

print(f"\n{split} collection complete.")
