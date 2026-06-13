"""
Gesture Recognizer — compatible with new MediaPipe Tasks API
Uses NormalizedLandmark objects (with .x, .y, .z attributes)
"""

import math
import numpy as np

# Landmark indices
WRIST=0; THUMB_TIP=4; INDEX_MCP=5; INDEX_PIP=6; INDEX_TIP=8
MIDDLE_MCP=9; MIDDLE_PIP=10; MIDDLE_TIP=12
RING_PIP=14; RING_TIP=16; PINKY_PIP=18; PINKY_TIP=20


class GestureRecognizer:

    SEVERITY = {
        "OPEN_PALM": "warning", "POINTING": "warning",
        "THUMBS_UP": "warning", "THUMBS_DOWN": "info",
        "VICTORY": "warning",   "PHONE": "critical",
        "WRITING": "info",      "FIST": "info",
        "IDLE": "ok",
    }
    COLORS = {
        "ok":       (100, 200, 100),
        "info":     (200, 200, 100),
        "warning":  (0, 165, 255),
        "critical": (0, 50, 255),
    }
    LABELS = {
        "OPEN_PALM": "Open Palm", "FIST": "Fist",
        "POINTING":  "Pointing",  "THUMBS_UP": "Thumbs Up",
        "THUMBS_DOWN": "Thumbs Down", "VICTORY": "Victory",
        "WRITING":   "Writing",   "PHONE": "Phone Sign",
        "IDLE":      "Hand Detected",
    }

    def classify_new(self, landmarks, hand_side: str) -> dict:
        """
        landmarks: list of NormalizedLandmark (.x, .y, .z)
        hand_side: "Left" or "Right"
        """
        pts = np.array([[lm.x, lm.y] for lm in landmarks])
        extended = self._fingers_extended(pts)
        gesture  = self._match_gesture(extended, pts)
        severity = self.SEVERITY[gesture]
        return {
            "gesture":  gesture,
            "label":    self.LABELS[gesture],
            "severity": severity,
            "color":    self.COLORS[severity],
            "hand":     hand_side,
        }

    # Keep old method for backward compat
    def classify(self, hand_landmarks, handedness: str) -> dict:
        lm   = hand_landmarks.landmark
        pts  = np.array([[l.x, l.y] for l in lm])
        extended = self._fingers_extended(pts)
        gesture  = self._match_gesture(extended, pts)
        severity = self.SEVERITY[gesture]
        return {
            "gesture":  gesture,
            "label":    self.LABELS[gesture],
            "severity": severity,
            "color":    self.COLORS[severity],
            "hand":     handedness,
        }

    def _fingers_extended(self, pts) -> dict:
        hand_up = pts[WRIST][1] > pts[MIDDLE_MCP][1]

        def tip_up(tip, pip):
            return pts[tip][1] < pts[pip][1] if hand_up else pts[tip][1] > pts[pip][1]

        thumb_dist = abs(pts[THUMB_TIP][0] - pts[INDEX_MCP][0])
        return {
            "thumb":  thumb_dist > 0.08,
            "index":  tip_up(INDEX_TIP,  INDEX_PIP),
            "middle": tip_up(MIDDLE_TIP, MIDDLE_PIP),
            "ring":   tip_up(RING_TIP,   RING_PIP),
            "pinky":  tip_up(PINKY_TIP,  PINKY_PIP),
        }

    def _match_gesture(self, ext, pts) -> str:
        t, i, m, r, p = ext["thumb"], ext["index"], ext["middle"], ext["ring"], ext["pinky"]
        count = sum([t, i, m, r, p])

        if t and p and not i and not m and not r:
            return "PHONE"
        if t and not i and not m and not r and not p:
            return "THUMBS_UP" if pts[THUMB_TIP][1] < pts[WRIST][1] - 0.05 else "THUMBS_DOWN"
        if i and m and not r and not p:
            return "VICTORY"
        if i and not m and not r and not p:
            return "POINTING"
        if count >= 4:
            return "OPEN_PALM"
        pinch = math.hypot(pts[THUMB_TIP][0]-pts[INDEX_TIP][0], pts[THUMB_TIP][1]-pts[INDEX_TIP][1])
        if pinch < 0.06 and not m and not r and not p:
            return "WRITING"
        if count == 0:
            return "FIST"
        return "IDLE"
