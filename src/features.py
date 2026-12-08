"""Hand landmark feature extraction shared by recording and live inference."""
import numpy as np


def landmarks_to_features(hand_landmarks):
    """Translate MediaPipe's 21 xyz landmarks into scale/position-normalized features."""
    points = np.asarray([[p.x, p.y, p.z] for p in hand_landmarks.landmark], dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError("Expected 21 three-dimensional hand landmarks")
    points -= points[0]  # wrist-relative translation invariance
    scale = float(np.linalg.norm(points[:, :2], axis=1).max())
    if scale > 1e-6:
        points /= scale
    return points.flatten()


def feature_columns():
    return ["f{:02d}".format(i) for i in range(63)]
