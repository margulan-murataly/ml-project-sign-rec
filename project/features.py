"""Превращение 21 точки руки MediaPipe в вектор признаков.

Используется и при сборе данных, и в real-time — чтобы признаки считались одинаково.
"""
import numpy as np

NUM_FEATURES = 42  # 21 точка * (x, y)


def landmarks_to_features(hand_landmarks, handedness_label="Right"):
    """hand_landmarks: results.multi_hand_landmarks[i]
    handedness_label: 'Left' / 'Right' из results.multi_handedness

    Возвращает список из 42 чисел.
    """
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)

    # 1) Относительно запястья (точка 0) -> не важно, где рука в кадре
    pts -= pts[0]

    # 2) Левую руку отражаем зеркально -> одна модель для обеих рук
    if handedness_label == "Left":
        pts[:, 0] = -pts[:, 0]

    # 3) Масштаб -> не важно, близко рука к камере или далеко
    scale = np.max(np.abs(pts))
    if scale > 0:
        pts /= scale

    return pts.flatten().tolist()
