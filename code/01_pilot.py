from picamera2 import Picamera2
from pathlib import Path
import time

states = ["empty", "stage1", "stage2", "stage3", "invalid"]

Path("pilot").mkdir(exist_ok=True)

camera = Picamera2()
config = camera.create_still_configuration(
    main={"size": (640, 480)}
)

camera.configure(config)
camera.start()
time.sleep(2)

try:
    for state in states:
        input(f"\nPrepare {state}, then press ENTER: ")
        time.sleep(2)

        path = f"pilot/{state}.jpg"

        start = time.perf_counter()
        camera.capture_file(path)
        elapsed = time.perf_counter() - start

        print(f"Saved: {path}")
        print(f"Capture time: {elapsed:.3f} seconds")
finally:
    camera.stop()
    camera.close()

print("\nAll five pilot images captured.")
