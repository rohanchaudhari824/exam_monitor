"""
AI-Powered Exam Monitoring System
==================================
Compatible with mediapipe >= 0.10.9 (Tasks API)
"""

import cv2
import numpy as np
import time
import urllib.request
import os
from collections import deque
from gesture_recognizer import GestureRecognizer
from alert_system import AlertSystem
from dashboard import Dashboard

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# Image lives at top-level mediapipe, not inside vision
mp_Image = mp.Image
mp_ImageFormat = mp.ImageFormat

# ─── Configuration ─────────────────────────────────────────────────────────────
CONFIG = {
    "camera_index": 0,
    "frame_width": 1280,
    "frame_height": 720,
    "max_allowed_faces": 1,
    "no_face_timeout_sec": 3,
    "fps_smoothing_frames": 30,
    "face_detection_confidence": 0.5,
    "hand_detection_confidence": 0.5,
    "hand_tracking_confidence": 0.5,
}

FACE_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
HAND_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
FACE_MODEL_PATH = "blaze_face_short_range.tflite"
HAND_MODEL_PATH = "hand_landmarker.task"
# ───────────────────────────────────────────────────────────────────────────────


def download_model(url, path):
    if not os.path.exists(path):
        print(f"[INFO] Downloading model: {path} ...")
        urllib.request.urlretrieve(url, path)
        print(f"[INFO] Downloaded: {path}")


class FaceDetectorWrapper:
    def __init__(self, model_path, confidence):
        base = mp_tasks.BaseOptions(model_asset_path=model_path)
        opts = mp_vision.FaceDetectorOptions(
            base_options=base,
            running_mode=VisionTaskRunningMode.IMAGE,
            min_detection_confidence=confidence,
        )
        self._detector = mp_vision.FaceDetector.create_from_options(opts)

    def process(self, rgb_frame):
        mp_image = mp_Image(image_format=mp_ImageFormat.SRGB, data=rgb_frame)
        return self._detector.detect(mp_image)

    def close(self):
        self._detector.close()


class HandLandmarkerWrapper:
    def __init__(self, model_path, det_conf, track_conf):
        base = mp_tasks.BaseOptions(model_asset_path=model_path)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base,
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)

    def process(self, rgb_frame):
        mp_image = mp_Image(image_format=mp_ImageFormat.SRGB, data=rgb_frame)
        return self._landmarker.detect(mp_image)

    def close(self):
        self._landmarker.close()


HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def draw_hand_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 200, 150), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), 4, (0, 150, 100), 1)


def run():
    print("[INFO] Starting AI Exam Monitor...")

    download_model(FACE_MODEL_URL, FACE_MODEL_PATH)
    download_model(HAND_MODEL_URL, HAND_MODEL_PATH)

    face_detector   = FaceDetectorWrapper(FACE_MODEL_PATH, CONFIG["face_detection_confidence"])
    hand_landmarker = HandLandmarkerWrapper(HAND_MODEL_PATH, CONFIG["hand_detection_confidence"], CONFIG["hand_tracking_confidence"])

    gesture_recognizer = GestureRecognizer()
    alert_system       = AlertSystem()
    dashboard          = Dashboard(CONFIG["frame_width"], CONFIG["frame_height"])

    cap = cv2.VideoCapture(CONFIG["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])

    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check CONFIG['camera_index'].")
        return

    fps_times           = deque(maxlen=CONFIG["fps_smoothing_frames"])
    last_face_seen_time = time.time()
    session_start       = time.time()
    frame_count         = 0

    print("[INFO] Exam Monitor running. Press Q to quit, R to reset alerts.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab frame — retrying...")
            continue

        frame_count += 1
        t_start = time.time()
        frame   = cv2.flip(frame, 1)
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ── Face detection ─────────────────────────────────────────────────
        face_result = face_detector.process(rgb)
        face_count  = 0

        if face_result.detections:
            face_count = len(face_result.detections)
            last_face_seen_time = time.time()
            for det in face_result.detections:
                bb = det.bounding_box
                x, y, w, h = bb.origin_x, bb.origin_y, bb.width, bb.height
                score = det.categories[0].score if det.categories else 0.0
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 220, 100), 2)
                cv2.putText(frame, f"Face {score:.0%}",
                            (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 220, 100), 2)

        # ── Hand detection ─────────────────────────────────────────────────
        hand_result       = hand_landmarker.process(rgb)
        detected_gestures = []

        if hand_result.hand_landmarks:
            for hand_landmarks, handedness in zip(
                hand_result.hand_landmarks,
                hand_result.handedness,
            ):
                draw_hand_landmarks(frame, hand_landmarks)
                hand_side = handedness[0].display_name
                gesture   = gesture_recognizer.classify_new(hand_landmarks, hand_side)
                detected_gestures.append(gesture)

                wrist = hand_landmarks[0]
                lx = int(wrist.x * frame.shape[1])
                ly = int(wrist.y * frame.shape[0]) - 20
                cv2.putText(frame, gesture["label"],
                            (lx - 40, ly), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, gesture["color"], 2)

        # ── Alerts ─────────────────────────────────────────────────────────
        absence_duration = time.time() - last_face_seen_time
        alert_system.evaluate(
            face_count=face_count,
            gestures=detected_gestures,
            absence_duration=absence_duration,
            max_faces=CONFIG["max_allowed_faces"],
            no_face_timeout=CONFIG["no_face_timeout_sec"],
        )

        fps_times.append(time.time() - t_start)
        fps = 1.0 / (sum(fps_times) / len(fps_times)) if fps_times else 0

        elapsed = int(time.time() - session_start)
        frame = dashboard.render(
            frame=frame, fps=fps, face_count=face_count,
            gestures=detected_gestures, alerts=alert_system.active_alerts,
            alert_log=alert_system.alert_log, elapsed_seconds=elapsed,
            frame_count=frame_count,
        )

        cv2.imshow("AI Exam Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            break
        elif key in (ord("r"), ord("R")):
            alert_system.reset()
            print("[INFO] Alerts reset.")

    cap.release()
    cv2.destroyAllWindows()
    face_detector.close()
    hand_landmarker.close()

    print(f"\n[INFO] Session ended. Total frames: {frame_count}")
    print(f"[INFO] Total alerts triggered: {len(alert_system.alert_log)}")


if __name__ == "__main__":
    run()
