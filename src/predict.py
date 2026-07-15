"""
Real-time hand sign recognition using the trained classifier.

Opens the webcam, detects hand landmarks each frame, predicts the
sign using the trained MLP classifier, and overlays the prediction
and confidence on screen.

Usage:
    python src/predict.py
"""

import os
import sys
import cv2
import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import HandLandmarkExtractor, landmarks_to_feature_vector

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "gesture_classifier.pkl")
ENCODER_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "label_encoder.pkl")


def main():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError(
            "Trained model not found. Run `python src/collect_data.py` to record "
            "samples, then `python src/train.py` to train the classifier first."
        )

    clf = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    extractor = HandLandmarkExtractor(max_num_hands=1)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    print("Hand sign recognition running. Press 'q' to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = extractor.process(frame_rgb)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            extractor.draw_landmarks(frame, hand)

            vec = landmarks_to_feature_vector(hand).reshape(1, -1)
            probs = clf.predict_proba(vec)[0]
            pred_idx = int(np.argmax(probs))
            pred_label = encoder.inverse_transform([pred_idx])[0]
            confidence = probs[pred_idx]

            text = f"{pred_label} ({confidence * 100:.1f}%)"
            color = (0, 200, 0) if confidence > 0.6 else (0, 165, 255)
            cv2.putText(frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, color, 3)
        else:
            cv2.putText(frame, "No hand detected", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.imshow("Hand Gesture Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    extractor.close()


if __name__ == "__main__":
    main()
