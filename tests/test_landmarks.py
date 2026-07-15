import os
import sys
import importlib.util
from collections import namedtuple
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import landmarks.py without triggering HandLandmarkExtractor's model
# file check (which requires the downloaded .task model), since we
# only need the pure landmarks_to_feature_vector function here.
_spec = importlib.util.spec_from_file_location(
    "landmarks_module", os.path.join(os.path.dirname(__file__), "..", "src", "landmarks.py")
)
landmarks_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(landmarks_module)

landmarks_to_feature_vector = landmarks_module.landmarks_to_feature_vector

Landmark = namedtuple("Landmark", ["x", "y", "z"])


def _make_fake_hand(offset=0.0):
    return [Landmark(x=0.1 * i + offset, y=0.1 * i + offset, z=0.0) for i in range(21)]


def test_output_shape():
    hand = _make_fake_hand()
    vec = landmarks_to_feature_vector(hand)
    assert vec.shape == (63,)
    assert vec.dtype == np.float32


def test_wrist_is_origin_after_normalization():
    hand = _make_fake_hand()
    vec = landmarks_to_feature_vector(hand).reshape(21, 3)
    assert abs(vec[0, 0]) < 1e-6
    assert abs(vec[0, 1]) < 1e-6
    assert abs(vec[0, 2]) < 1e-6


def test_translation_invariance():
    """Shifting the whole hand in space should produce the same
    normalized feature vector, since we translate relative to the wrist."""
    hand_a = _make_fake_hand(offset=0.0)
    hand_b = _make_fake_hand(offset=0.5)

    vec_a = landmarks_to_feature_vector(hand_a)
    vec_b = landmarks_to_feature_vector(hand_b)

    assert np.allclose(vec_a, vec_b, atol=1e-5)


def test_degenerate_scale_does_not_crash():
    """All landmarks at the same point (scale_ref = 0) should not raise
    a division-by-zero error."""
    hand = [Landmark(x=0.5, y=0.5, z=0.5) for _ in range(21)]
    vec = landmarks_to_feature_vector(hand)
    assert vec.shape == (63,)
    assert np.all(np.isfinite(vec))
