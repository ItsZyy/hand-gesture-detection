import cv2
import time
import math
import pygame
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# =========================
# AUDIO INIT
# =========================
pygame.mixer.init()

sound_selamat  = pygame.mixer.Sound("SELAMAT.mp3")
sound_suksess  = pygame.mixer.Sound("SUKSESS.mp3")
sound_berjuang = pygame.mixer.Sound("BERJUANG.mp3")

gesture_sound = {
    "SELAMAT": sound_selamat,
    "SUKSESS": sound_suksess,
    "BERJUANG": sound_berjuang
}

# =========================
# DISTANCE FUNCTION
# =========================
def distance(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)

# =========================
# MEDIAPIPE HAND LANDMARKER
# =========================
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)

# =========================
# CAMERA
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Kamera tidak terdeteksi")
    exit()

last_gesture = None
stable_gesture = None
gesture_count = 0
last_sound_time = 0

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    gesture = None

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]

        index_open  = lm[8].y  < lm[6].y
        middle_open = lm[12].y < lm[10].y
        ring_open   = lm[16].y < lm[14].y
        pinky_open  = lm[20].y < lm[18].y

        thumb_ratio = distance(lm[4], lm[0]) / distance(lm[9], lm[0])
        thumb_open = thumb_ratio > 0.6

        # ✋ Tangan terbuka → SELAMAT
        if index_open and middle_open and ring_open and pinky_open:
            gesture = "SELAMAT"

        # 🤟 Metal → BERJUANG
        elif index_open and pinky_open and not middle_open and not ring_open:
            gesture = "BERJUANG"

        # 👍 Jempol → SUKSESS
        elif thumb_open and not index_open and not middle_open and not ring_open and not pinky_open:
            gesture = "SUKSESS"

    # RESET JIKA TIDAK ADA TANGAN
    if gesture is None:
        stable_gesture = None
        gesture_count = 0
        last_gesture = None
        cv2.putText(frame, "Tidak terdeteksi", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("Gesture Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    # STABILISASI
    if gesture == stable_gesture:
        gesture_count += 1
    else:
        stable_gesture = gesture
        gesture_count = 1

    # PLAY SOUND
    if (
        gesture_count >= 3 and
        gesture != last_gesture and
        time.time() - last_sound_time > 1
    ):
        last_gesture = gesture
        last_sound_time = time.time()
        print("PLAY:", gesture)
        gesture_sound[gesture].play()

    cv2.putText(frame, gesture, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Gesture Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
