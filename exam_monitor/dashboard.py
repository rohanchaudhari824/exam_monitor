"""
Dashboard
=========
Renders all HUD overlays onto the OpenCV frame:
  - Top status bar  (FPS, timer, frame count)
  - Left info panel (face count, hand gestures)
  - Right alert panel (active alerts + recent log)
  - Bottom status strip (overall system state)
"""

import cv2
import numpy as np
import time
from typing import List


# ── Color palette (BGR) ────────────────────────────────────────────────────────
C = {
    "bg_dark":    (20,  20,  20),
    "bg_panel":   (35,  35,  35),
    "border":     (70,  70,  70),
    "white":      (240, 240, 240),
    "green":      (80,  200, 80),
    "yellow":     (50,  210, 210),
    "orange":     (0,   165, 255),
    "red":        (50,  50,  230),
    "blue":       (220, 140, 60),
    "cyan":       (200, 200, 50),
    "ok":         (80,  200, 80),
    "warning":    (0,   165, 255),
    "critical":   (50,  50,  230),
    "info":       (50,  200, 200),
}

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_MONO  = cv2.FONT_HERSHEY_PLAIN


class Dashboard:
    def __init__(self, width: int, height: int):
        self.W = width
        self.H = height
        self._session_alerts_count = 0

    def render(
        self,
        frame,
        fps: float,
        face_count: int,
        gestures: list,
        alerts: list,
        alert_log: list,
        elapsed_seconds: int,
        frame_count: int,
    ):
        overlay = frame.copy()

        self._draw_top_bar(overlay, fps, elapsed_seconds, frame_count)
        self._draw_left_panel(overlay, face_count, gestures)
        self._draw_right_panel(overlay, alerts, alert_log)
        self._draw_bottom_strip(overlay, face_count, alerts)

        # Blend overlay with transparency
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        return frame

    # ── Top status bar ─────────────────────────────────────────────────────────
    def _draw_top_bar(self, frame, fps, elapsed, frame_count):
        bar_h = 44
        cv2.rectangle(frame, (0, 0), (self.W, bar_h), C["bg_dark"], -1)
        cv2.line(frame, (0, bar_h), (self.W, bar_h), C["border"], 1)

        # Title
        cv2.putText(frame, "AI EXAM MONITOR", (12, 29),
                    FONT, 0.7, C["cyan"], 2)

        # FPS
        fps_color = C["green"] if fps >= 20 else C["yellow"] if fps >= 10 else C["red"]
        cv2.putText(frame, f"FPS: {fps:.1f}", (310, 29),
                    FONT, 0.6, fps_color, 1)

        # Timer
        mins, secs = divmod(elapsed, 60)
        cv2.putText(frame, f"Session: {mins:02d}:{secs:02d}", (430, 29),
                    FONT, 0.6, C["white"], 1)

        # Frame count
        cv2.putText(frame, f"Frame: {frame_count:06d}", (610, 29),
                    FONT, 0.6, C["white"], 1)

        # Live indicator (blinking dot)
        dot_color = C["red"] if int(time.time() * 2) % 2 == 0 else C["bg_dark"]
        cv2.circle(frame, (self.W - 30, 22), 8, dot_color, -1)
        cv2.putText(frame, "LIVE", (self.W - 80, 29),
                    FONT, 0.5, C["white"], 1)

    # ── Left info panel ────────────────────────────────────────────────────────
    def _draw_left_panel(self, frame, face_count, gestures):
        px, py = 10, 60
        pw, ph = 230, 260
        self._panel(frame, px, py, pw, ph, "DETECTION STATUS")

        # Face count
        face_color = C["green"] if face_count == 1 else (
            C["red"] if face_count > 1 else C["orange"]
        )
        face_status = "OK" if face_count == 1 else (
            "MULTIPLE!" if face_count > 1 else "ABSENT"
        )
        self._label_value(frame, "Faces:", f"{face_count}  [{face_status}]",
                          px + 10, py + 50, face_color)

        # Face presence bar
        bar_fill = min(face_count, 3) / 3
        self._progress_bar(frame, px + 10, py + 68, pw - 20, 10, bar_fill, face_color)

        # Divider
        cv2.line(frame, (px + 10, py + 90), (px + pw - 10, py + 90), C["border"], 1)

        # Hands
        hand_count = len(gestures)
        self._label_value(frame, "Hands:", str(hand_count),
                          px + 10, py + 115, C["white"])

        # Gesture list
        if gestures:
            for idx, g in enumerate(gestures[:2]):   # Max 2 hands
                g_color = g["color"]
                text = f"  {g['hand']}: {g['label']}"
                cv2.putText(frame, text, (px + 10, py + 140 + idx * 28),
                            FONT, 0.45, g_color, 1)
                # Severity badge
                sev = g["severity"].upper()
                cv2.putText(frame, f"[{sev}]",
                            (px + 10, py + 156 + idx * 28),
                            FONT, 0.4, g_color, 1)
        else:
            cv2.putText(frame, "  No hands detected", (px + 10, py + 145),
                        FONT, 0.44, C["border"], 1)

    # ── Right alert panel ──────────────────────────────────────────────────────
    def _draw_right_panel(self, frame, active_alerts, alert_log):
        pw, ph = 320, 320
        px = self.W - pw - 10
        py = 60
        self._panel(frame, px, py, pw, ph, "ALERTS")

        # Alert count summary
        total = len(alert_log)
        cv2.putText(frame, f"Total triggered: {total}",
                    (px + 10, py + 50), FONT, 0.45, C["white"], 1)

        # Divider
        cv2.line(frame, (px + 10, py + 62), (px + pw - 10, py + 62), C["border"], 1)

        if active_alerts:
            cv2.putText(frame, "ACTIVE:", (px + 10, py + 80),
                        FONT, 0.5, C["red"], 1)
            for idx, alert in enumerate(active_alerts[-3:]):  # Show last 3
                acy = py + 102 + idx * 46
                age_frac = max(0, 1 - alert.age / 4.0)
                bar_color = alert.color_bgr

                # Alert box
                cv2.rectangle(frame, (px + 8, acy - 18), (px + pw - 8, acy + 22),
                              C["bg_panel"], -1)
                cv2.rectangle(frame, (px + 8, acy - 18), (px + pw - 8, acy + 22),
                              bar_color, 1)

                # Icon + severity
                cv2.putText(frame, f"{alert.icon} {alert.severity.upper()}",
                            (px + 14, acy), FONT, 0.45, bar_color, 1)

                # Message (word-wrap at ~38 chars)
                msg = alert.message
                if len(msg) > 38:
                    msg = msg[:36] + "…"
                cv2.putText(frame, msg, (px + 14, acy + 16),
                            FONT, 0.38, C["white"], 1)

                # Fade-out bar
                bar_w = int((pw - 20) * age_frac)
                cv2.rectangle(frame, (px + 10, acy + 24),
                              (px + 10 + bar_w, acy + 26), bar_color, -1)
        else:
            cv2.putText(frame, "No active alerts", (px + 10, py + 90),
                        FONT, 0.5, C["green"], 1)
            cv2.putText(frame, "Monitoring normally...", (px + 10, py + 115),
                        FONT, 0.42, C["border"], 1)

        # Recent log (last 3 entries)
        log_y = py + ph - 100
        cv2.line(frame, (px + 10, log_y), (px + pw - 10, log_y), C["border"], 1)
        cv2.putText(frame, "RECENT LOG:", (px + 10, log_y + 18),
                    FONT, 0.42, C["border"], 1)

        recent = alert_log[-3:][::-1]
        for idx, a in enumerate(recent):
            mins, secs = divmod(int(a.timestamp % 3600), 60)
            entry = f"{mins:02d}:{secs:02d} {a.icon} {a.code}"
            cv2.putText(frame, entry, (px + 10, log_y + 36 + idx * 18),
                        FONT, 0.38, a.color_bgr, 1)

    # ── Bottom status strip ────────────────────────────────────────────────────
    def _draw_bottom_strip(self, frame, face_count, active_alerts):
        strip_h = 34
        y = self.H - strip_h
        cv2.rectangle(frame, (0, y), (self.W, self.H), C["bg_dark"], -1)
        cv2.line(frame, (0, y), (self.W, y), C["border"], 1)

        # Overall status
        if active_alerts:
            worst = max(active_alerts, key=lambda a: ["info","warning","critical"].index(a.severity))
            status_color = worst.color_bgr
            status_text  = f"STATUS: {worst.severity.upper()} — {worst.message[:60]}"
        elif face_count == 1:
            status_color = C["green"]
            status_text  = "STATUS: OK — Monitoring normally"
        elif face_count == 0:
            status_color = C["orange"]
            status_text  = "STATUS: WAITING — No face detected"
        else:
            status_color = C["red"]
            status_text  = f"STATUS: ALERT — {face_count} faces detected"

        cv2.putText(frame, status_text, (12, y + 22),
                    FONT, 0.52, status_color, 1)

        # Shortcut hints
        cv2.putText(frame, "Q: Quit   R: Reset Alerts",
                    (self.W - 250, y + 22), FONT, 0.42, C["border"], 1)

    # ── Helpers ────────────────────────────────────────────────────────────────
    def _panel(self, frame, x, y, w, h, title):
        cv2.rectangle(frame, (x, y), (x + w, y + h), C["bg_panel"], -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), C["border"], 1)
        # Title bar
        cv2.rectangle(frame, (x, y), (x + w, y + 28), C["bg_dark"], -1)
        cv2.putText(frame, title, (x + 8, y + 19),
                    FONT, 0.48, C["cyan"], 1)

    def _label_value(self, frame, label, value, x, y, color):
        cv2.putText(frame, label, (x, y), FONT, 0.48, C["white"], 1)
        cv2.putText(frame, value, (x + 80, y), FONT, 0.48, color, 1)

    def _progress_bar(self, frame, x, y, w, h, fraction, color):
        cv2.rectangle(frame, (x, y), (x + w, y + h), C["border"], 1)
        fill = int(w * max(0, min(1, fraction)))
        if fill > 0:
            cv2.rectangle(frame, (x, y), (x + fill, y + h), color, -1)
