"""
Train a hand-sign classifier on the landmark dataset collected by
src/collect_data.py.

We use scikit-learn's MLPClassifier (a small feedforward neural net)
on the 63-dim normalized landmark features rather than a CNN on raw
images. Since MediaPipe already distills each frame down to 21 3D
joint positions, a lightweight MLP trains in seconds on CPU and
generalizes well -- there's no need for convolutional layers when the
input is already a compact geometric feature vector rather than a
full image.

Usage:
    python src/train.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "gestures.csv")
MODEL_OUT = os.path.join(os.path.dirname(__file__), "..", "models", "gesture_classifier.pkl")
ENCODER_OUT = os.path.join(os.path.dirname(__file__), "..", "models", "label_encoder.pkl")


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"No dataset found at {DATA_PATH}. "
            "Run `python src/collect_data.py` first to record hand-sign samples."
        )

    df = pd.read_csv(DATA_PATH)
    if len(df) < 10:
        raise RuntimeError(
            f"Only {len(df)} samples found -- collect more data before training "
            "(aim for at least 30-50 samples per sign)."
        )

    X = df.drop(columns=["label"]).values
    y_raw = df["label"].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    print(f"Loaded {len(X)} samples across {len(encoder.classes_)} classes: "
          f"{list(encoder.classes_)}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y if min(np.bincount(y)) >= 2 else None,
    )

    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=500,
        random_state=42,
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"\nValidation accuracy: {acc:.4f}\n")
    print(classification_report(y_val, y_pred, target_names=encoder.classes_))

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(clf, MODEL_OUT)
    joblib.dump(encoder, ENCODER_OUT)
    print(f"Model saved to {MODEL_OUT}")
    print(f"Label encoder saved to {ENCODER_OUT}")


if __name__ == "__main__":
    main()
