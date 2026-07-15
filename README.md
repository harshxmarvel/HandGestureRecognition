# Hand Gesture Recognition System ✋

**Real-time static hand-sign recognition using MediaPipe hand landmarks + a lightweight neural classifier.**

Recognizes hand signs (e.g. sign-language letters, custom gestures) from a live webcam feed. Instead of classifying raw pixels with a CNN, this project extracts 21 3D hand-joint landmarks per frame using MediaPipe and classifies the *geometric shape* of the hand — faster, more robust to lighting/background/skin-tone variation, and trainable on CPU in seconds.

## How it works

1. **Landmark extraction** — MediaPipe's HandLandmarker detects 21 3D joint positions per hand (wrist, finger joints, fingertips) in every webcam frame.
2. **Normalization** — landmarks are translated so the wrist sits at the origin, then scaled by a reference bone length, making the feature vector invariant to hand size, distance from camera, and position in frame.
3. **Classification** — the normalized 63-dim feature vector (21 points × x,y,z) is fed into a small MLP classifier trained on your own recorded samples.

## Project structure

```
HandGestureRecognition/
├── src/
│   ├── landmarks.py       # MediaPipe wrapper + landmark normalization
│   ├── download_model.py   # Downloads the MediaPipe .task model file
│   ├── collect_data.py      # Record labeled hand-sign samples from webcam
│   ├── train.py             # Train the MLP classifier
│   └── predict.py           # Real-time recognition demo
├── tests/test_landmarks.py # Unit tests for the normalization logic
├── data/                    # Collected gesture samples (gestures.csv)
└── models/                  # Downloaded model + trained classifier
```

## Setup

```bash
git clone https://github.com/<your-username>/HandGestureRecognition.git
cd HandGestureRecognition
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/download_model.py   # downloads MediaPipe's hand_landmarker.task (~10MB)
```

## Usage

### 1. Collect training data
```bash
python src/collect_data.py
```
- Press a letter/number key to set the current label (e.g. `A` for the sign representing "A")
- Hold the sign steady in front of your webcam and press **SPACE** to capture a sample
- Aim for 30–50 samples per sign, varying hand angle/distance slightly each time
- Press `q` when done — samples save to `data/gestures.csv`

### 2. Train the classifier
```bash
python src/train.py
```
Trains an MLP on your collected samples and prints a validation accuracy report. Saves `models/gesture_classifier.pkl` and `models/label_encoder.pkl`.

### 3. Run real-time recognition
```bash
python src/predict.py
```
Opens your webcam and overlays the predicted sign + confidence live. Press `q` to quit.

## Running tests

```bash
python -m pytest tests/
```

## Tech stack

- **Python 3.10+**
- **MediaPipe** (Tasks API) — hand landmark detection
- **OpenCV** — webcam capture & rendering
- **scikit-learn** — MLP classifier, train/val split, metrics
- **pandas / NumPy** — data handling

## Why landmarks instead of a CNN on raw images?

A CNN trained directly on hand images needs thousands of samples across varied lighting, backgrounds, and skin tones to generalize. MediaPipe already solves that hard vision problem — it outputs consistent, normalized joint coordinates regardless of those factors. Classifying *those* coordinates means the downstream model can be tiny (a few hundred parameters) and still generalize from a few dozen samples per sign, since the input space is already geometric rather than pixel-based.

## Roadmap

- [ ] Support two-handed gestures (num_hands=2)
- [ ] Add a temporal buffer + majority voting to reduce flicker in predictions
- [ ] Expand to a full sign-language alphabet with a pre-trained public dataset
- [ ] Package as a Flask API for remote inference

## License

MIT — see [LICENSE](LICENSE).
