import cv2
import mediapipe as mp
import math
import os
import numpy as np
# MediaPipe main
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

# Volume min/max (distance pixels)
MIN_DIST = 30
MAX_DIST = 200

def set_volume(vol):
    os.system(f"amixer set Master {vol}% > /dev/null")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            lm = hand.landmark

            # Pouce (4) et index (8)
            x1, y1 = int(lm[4].x * frame.shape[1]), int(lm[4].y * frame.shape[0])
            x2, y2 = int(lm[8].x * frame.shape[1]), int(lm[8].y * frame.shape[0])

            # Dessin
            cv2.circle(frame, (x1, y1), 8, (0,255,0), -1)
            cv2.circle(frame, (x2, y2), 8, (0,255,0), -1)
            cv2.line(frame, (x1,y1), (x2,y2), (255,0,0), 3)

            # Distance
            dist = math.hypot(x2 - x1, y2 - y1)

            # Conversion distance → volume
            vol = np.interp(dist, [MIN_DIST, MAX_DIST], [0, 100])
            vol = int(vol)

            set_volume(vol)

            # Affichage
            cv2.putText(frame, f"Volume: {vol}%",
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,255,0), 2)

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Volume Control - Linux", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC pour quitter
        break

cap.release()
cv2.destroyAllWindows()
