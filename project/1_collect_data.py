"""Сбор данных: показываете жест на камеру, точки руки пишутся в data/asl_data.csv

Запуск:
    python 1_collect_data.py --person margulan
    python 1_collect_data.py --person margulan --classes A B C        # только эти жесты

Управление:
    S — начать запись текущего жеста (после отсчёта 3 сек)
    N — пропустить жест
    Q — выйти (уже записанное сохраняется)
"""
import argparse
import csv
import os
import time

import cv2
import mediapipe as mp

from features import landmarks_to_features, NUM_FEATURES

# --- НАСТРОЙКИ ---
DEFAULT_CLASSES = ['H', 'E', 'L', 'O', 'SPACE', 'DELETE', 'NOTHING']
SAMPLES_PER_CLASS = 100   # сколько примеров записать для каждого жеста
FRAME_STRIDE = 2          # сохраняем каждый 2-й кадр (примеры чуть разнообразнее)
COUNTDOWN_SEC = 3
DATA_FILE = os.path.join('data', 'asl_data.csv')

HINTS = {
    'SPACE': 'open palm, fingers spread',
    'DELETE': 'thumb down',
    'NOTHING': 'relaxed hand, random poses',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--person', required=True, help='кто показывает (имя латиницей)')
    p.add_argument('--classes', nargs='+', default=DEFAULT_CLASSES)
    p.add_argument('--samples', type=int, default=SAMPLES_PER_CLASS)
    p.add_argument('--camera', type=int, default=0)
    return p.parse_args()


def put(frame, text, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    args = parse_args()
    os.makedirs('data', exist_ok=True)

    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'w', newline='') as f:
            header = ['label', 'person'] + [f'f{i}' for i in range(NUM_FEATURES)]
            csv.writer(f).writerow(header)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.7, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print('Камера не открылась. Проверьте разрешение на камеру для Terminal '
              '(System Settings -> Privacy & Security -> Camera).')
        return

    def read_frame():
        ok, frame = cap.read()
        if not ok:
            return None, None
        frame = cv2.flip(frame, 1)
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_hand_landmarks:
            for hl in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
        return frame, res

    f_out = open(DATA_FILE, 'a', newline='')
    writer = csv.writer(f_out)
    quit_all = False

    for i, gesture in enumerate(args.classes):
        # --- 1. Ожидание ---
        skip = False
        while True:
            frame, res = read_frame()
            if frame is None:
                quit_all = True
                break
            hand_ok = bool(res.multi_hand_landmarks)
            put(frame, f'[{i + 1}/{len(args.classes)}] Gesture: "{gesture}"', 40, (0, 255, 0), 1.0)
            if gesture in HINTS:
                put(frame, f'({HINTS[gesture]})', 75, (0, 255, 255), 0.7)
            put(frame, 'S = start   N = skip   Q = quit', 110)
            put(frame, 'hand: OK' if hand_ok else 'hand: NOT FOUND', 145,
                (0, 255, 0) if hand_ok else (0, 0, 255))
            cv2.imshow('Data Collection', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                break
            if key == ord('n'):
                skip = True
                break
            if key == ord('q'):
                quit_all = True
                break
        if quit_all:
            break
        if skip:
            continue

        # --- 2. Отсчёт ---
        t0 = time.time()
        while time.time() - t0 < COUNTDOWN_SEC:
            frame, _ = read_frame()
            if frame is None:
                break
            left = COUNTDOWN_SEC - int(time.time() - t0)
            put(frame, f'"{gesture}" in {left}...', 60, (0, 255, 255), 1.5)
            cv2.imshow('Data Collection', frame)
            cv2.waitKey(1)

        # --- 3. Запись ---
        count, frame_idx = 0, 0
        while count < args.samples:
            frame, res = read_frame()
            if frame is None:
                quit_all = True
                break
            frame_idx += 1
            if res.multi_hand_landmarks and frame_idx % FRAME_STRIDE == 0:
                hl = res.multi_hand_landmarks[0]
                hand_label = res.multi_handedness[0].classification[0].label
                writer.writerow([gesture, args.person] + landmarks_to_features(hl, hand_label))
                count += 1

            put(frame, f'REC "{gesture}": {count}/{args.samples}', 40, (0, 0, 255), 1.0)
            put(frame, 'move hand a bit: closer/farther, rotate slightly', 75, (255, 255, 255), 0.6)
            bar_w = int(600 * count / args.samples)
            cv2.rectangle(frame, (20, 95), (20 + bar_w, 115), (0, 0, 255), -1)
            cv2.rectangle(frame, (20, 95), (620, 115), (255, 255, 255), 2)
            cv2.imshow('Data Collection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                quit_all = True
                break
        f_out.flush()
        print(f'{gesture}: записано {count}')
        if quit_all:
            break

    f_out.close()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print(f'Готово! Данные в {DATA_FILE}')


if __name__ == '__main__':
    main()
