"""
Hand landmark extraction using MediaPipe's HandLandmarker task.

MediaPipe's hand model returns 21 3D landmarks per detected hand
(wrist, finger joints, fingertips). Rather than classifying raw
pixels (which is sensitive to lighting, background, skin tone, and
camera angle), we classify the *shape* of the hand using these
landmark coordinates -- this is both far more robust and far
cheaper to train than an image-based CNN.

NOTE: MediaPipe 0.10+ replaced the old `mp.solutions.hands` API with
the newer Tasks API used here. It requires a `.task` model file --
run `python src/download_model.py` once before using this module.

Reference: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
"""

import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "hand_landmarker.task")

# Hand skeleton connections (index pairs), used for drawing the overlay.
# This mirrors the standard 21-point MediaPipe hand topology.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (0, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (0, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (5, 9), (9, 13), (13, 17),               # palm
]


class HandLandmarkExtractor:
    def __init__(self, model_path: str = MODEL_PATH, max_num_hands: int = 1,
                 min_detection_confidence: float = 0.6,
                 min_tracking_confidence: float = 0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at {model_path}. "
                "Run `python src/download_model.py` first to download it."
            )

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._timestamp_ms = 0

    def process(self, frame_rgb: np.ndarray):
        """
        Args:
            frame_rgb: an RGB image (H, W, 3), e.g. from cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        Returns:
            HandLandmarkerResult. Use `.hand_landmarks` (a list of hands,
            each a list of 21 landmark objects with .x, .y, .z) to access
            detections.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        self._timestamp_ms += 33  # assume ~30fps if caller doesn't track real time
        return self.landmarker.detect_for_video(mp_image, self._timestamp_ms)

    @staticmethod
    def draw_landmarks(frame_bgr: np.ndarray, hand_landmarks) -> None:
        """Draws the hand skeleton overlay directly onto frame_bgr (in place)."""
        import cv2
        h, w = frame_bgr.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame_bgr, points[a], points[b], (0, 200, 0), 2)
        for x, y in points:
            cv2.circle(frame_bgr, (x, y), 4, (0, 120, 255), -1)

    def close(self):
        self.landmarker.close()


def landmarks_to_feature_vector(hand_landmarks) -> np.ndarray:
    """
    Converts MediaPipe's 21 landmarks (x, y, z each) into a
    normalized, translation- and scale-invariant feature vector.

    Normalization strategy:
    1. Translate so the wrist (landmark 0) is the origin.
    2. Scale by the distance from wrist to middle-finger MCP joint
       (landmark 9), so the feature vector is invariant to how close
       the hand is to the camera.

    This normalization is what makes the classifier work regardless
    of hand size, distance from camera, or position in frame.

    Args:
        hand_landmarks: a list of 21 landmark objects (each with .x, .y, .z),
                         e.g. result.hand_landmarks[0]

    Returns:
        np.ndarray of shape (63,) -- 21 landmarks x (x, y, z)
    """
    coords = np.array(
        [[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32
    )

    wrist = coords[0].copy()
    coords -= wrist

    scale_ref = np.linalg.norm(coords[9])
    if scale_ref < 1e-6:
        scale_ref = 1.0
    coords /= scale_ref

    return coords.flatten()
