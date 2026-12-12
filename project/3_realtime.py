"""Распознавание жестов в реальном времени.

Запуск:
    python 3_realtime.py

Держите жест ~1 секунду — буква добавится в текст.
    C — очистить текст,  Q — выйти
"""
import os
import time
from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp

from features import landmarks_to_features

MODEL_FILE = os.path.join('models', 'model.pkl')
CONF_THRESHOLD = 0.7   # минимальная уверенность модели
WINDOW = 15            # сколько последних кадров учитываем
MIN_VOTES = 12         # сколько из них должны совпасть
COOLDOWN_SEC = 1.0     # пауза после добавления буквы

model = joblib.load(MODEL_FILE)
classes = model.classes_

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.7, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
history = deque(maxlen=WINDOW)
text = ''
last_added_time = 0
last_added = None
prev_t = time.time()


def put(frame, s, pos, color=(255, 255, 255), scale=0.9):
    cv2.putText(frame, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
    cv2.putText(frame, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    label, conf = None, 0.0
    if res.multi_hand_landmarks:
        hl = res.multi_hand_landmarks[0]
        hand_label = res.multi_handedness[0].classification[0].label
        mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        probs = model.predict_proba([landmarks_to_features(hl, hand_label)])[0]
        idx = probs.argmax()
        label, conf = classes[idx], probs[idx]
        history.append(label if conf >= CONF_THRESHOLD else None)
    else:
        history.clear()
        last_added = None  # рука ушла из кадра -> можно повторить ту же букву

    # --- Сглаживание: буква принимается, если держится стабильно ---
    stable = None
    if len(history) == WINDOW:
        top, votes = Counter(history).most_common(1)[0]
        if top is not None and votes >= MIN_VOTES:
            stable = top

    now = time.time()
    if stable and stable != 'NOTHING' and now - last_added_time > COOLDOWN_SEC \
            and stable != last_added:
        if stable == 'SPACE':
            text += ' '
        elif stable == 'DELETE':
            text = text[:-1]
        else:
            text += stable
        last_added, last_added_time = stable, now
        history.clear()
    if stable is None and len(history) == WINDOW:
        last_added = None  # сменили жест -> ту же букву можно добавить снова

    # --- Отрисовка ---
    fps = 1 / max(now - prev_t, 1e-6)
    prev_t = now
    if label:
        color = (0, 255, 0) if conf >= CONF_THRESHOLD else (0, 165, 255)
        put(frame, f'{label}  {conf:.0%}', (20, 50), color, 1.3)
    else:
        put(frame, 'no hand', (20, 50), (0, 0, 255), 1.0)
    # полоска "фиксации": заполняется, пока держите жест
    votes_now = Counter(history).most_common(1)[0][1] if history and history[-1] else 0
    cv2.rectangle(frame, (20, 70), (20 + int(200 * min(votes_now / MIN_VOTES, 1)), 85), (0, 255, 0), -1)
    cv2.rectangle(frame, (20, 70), (220, 85), (255, 255, 255), 2)
    put(frame, f'FPS {fps:.0f}', (w - 140, 40), scale=0.7)

    cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
    put(frame, 'Text: ' + text[-30:] + '_', (20, h - 25), (255, 255, 255), 1.1)
    put(frame, 'C = clear  Q = quit', (w - 300, h - 80), scale=0.6)

    cv2.imshow('Sign Recognition', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c'):
        text = ''

cap.release()
hands.close()
cv2.destroyAllWindows()
