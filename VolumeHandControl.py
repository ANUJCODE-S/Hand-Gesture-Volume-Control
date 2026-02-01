import cv2
import mediapipe as mp
import math
import numpy as np
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from ctypes import cast, POINTER
import comtypes
import time

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# -------- Volume Control Setup --------
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(
    IAudioEndpointVolume._iid_, comtypes.CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
minVol, maxVol = volume.GetVolumeRange()[:2]

# For FPS
pTime = 0

# Smoothing factor
smooth = 5
volBar = 400
volPer = 0
vol = 0

while True:
    success, img = cap.read()
    if not success:
        continue

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    lmList = []

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:

            for id, lm in enumerate(handLms.landmark):
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmList.append([id, cx, cy])

            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

        if lmList:
            # Thumb tip and Index tip
            x1, y1 = lmList[4][1], lmList[4][2]
            x2, y2 = lmList[8][1], lmList[8][2]

            cv2.circle(img, (x1, y1), 10, (255, 0, 255), -1)
            cv2.circle(img, (x2, y2), 10, (255, 0, 255), -1)
            cv2.line(img, (x1, y1), (x2, y2), (255, 0, 0), 2)

            length = math.hypot(x2 - x1, y2 - y1)

            # ----- Gesture-Based Volume Control -----
            # Clamp length between normal range
            length = np.interp(length, [20, 150], [20, 150])

            # Convert to volume level
            vol = np.interp(length, [20, 150], [minVol, maxVol])
            volBar = np.interp(length, [20, 150], [400, 150])
            volPer = np.interp(length, [20, 150], [0, 100])

            # Apply volume (smooth)
            volume.SetMasterVolumeLevel(vol, None)

            # Mute Gesture (pinch completely)
            if length < 25:
                cv2.putText(img, "MUTE", (50, 450),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                volume.SetMasterVolumeLevel(minVol, None)

    # ------------- Draw Volume Bar ---------------
    cv2.rectangle(img, (50, 150), (85, 400), (0, 255, 0), 3)
    cv2.rectangle(img, (50, int(volBar)), (85, 400), (0, 255, 0), -1)
    cv2.putText(img, f'{int(volPer)} %', (40, 430),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # ---------------- FPS ------------------------
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (500, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

    cv2.imshow("Hand Volume Controller", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
