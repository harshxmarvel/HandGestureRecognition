"""
Data collection tool for the hand sign dataset.

Controls:
  - Press a letter/digit key (e.g. 'a', 'b', '1') to set the CURRENT
    LABEL being recorded.
  - Press SPACE to capture one sample of the current label from the
    live hand landmarks.
  - Press 'q' to quit and save.

Each sample is a 63-dim normalized landmark feature vector (see
src/landmarks.py) appended to data/gestures.csv along with its label.

Usage:
    python src/collect_data.py
"""

import os
import csv
import sys
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import HandLandmarkExtractor, landmarks_to_feature_vector

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")


def ensure_csv_header():
    if not os.path.exists(DATA_PATH):
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        with open(DATA_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            header = ["label"] + [f"f{i}" for i in range(63)]
            writer.writerow(header)


def main():
    ensure_csv_header()
    extractor = HandLandmarkExtractor(max_num_hands=1)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    current_label = None
    samples_this_label = 0

    print("Data collection started.")
    print("Press a letter/number key to set the label, SPACE to capture, 'q' to quit.")

    with open(DATA_PATH, "a", newline="") as f:
        writer = csv.writer(f)

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = extractor.process(frame_rgb)

            hand_present = bool(result.hand_landmarks)
            if hand_present:
                extractor.draw_landmarks(frame, result.hand_landmarks[0])

            label_text = f"Label: {current_label or '(none - press a key)'}  Samples: {samples_this_label}"
            cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2)
            cv2.putText(frame, "SPACE=capture  q=quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Data Collection - Hand Gesture Recognition", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord(" "):
                if hand_present:
                    if current_label is None:
                        print("Set a label first by pressing a letter/number key.")
                    else:
                        vec = landmarks_to_feature_vector(result.hand_landmarks[0])
                        writer.writerow([current_label] + vec.tolist())
                        samples_this_label += 1
                        print(f"Captured sample #{samples_this_label} for label '{current_label}'")
                else:
                    print("No hand detected -- nothing captured.")
            elif chr(key).isalnum() if 32 < key < 127 else False:
                current_label = chr(key).upper()
                samples_this_label = 0

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()
    print(f"Data collection finished. Saved to {DATA_PATH}")


if __name__ == "__main__":
    main()
