"""
Downloads the MediaPipe HandLandmarker model file (.task) required by
src/landmarks.py. Run this once after installing requirements:

    python src/download_model.py
"""

import os
import urllib.request

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUT_PATH = os.path.join(OUT_DIR, "hand_landmarker.task")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    if os.path.exists(OUT_PATH):
        print(f"Model already exists at {OUT_PATH}, skipping download.")
        return

    print(f"Downloading hand_landmarker.task from {MODEL_URL} ...")
    urllib.request.urlretrieve(MODEL_URL, OUT_PATH)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
