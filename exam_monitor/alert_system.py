"""
Alert System
============
Evaluates monitoring data and generates context-aware alerts.

Alert severity levels:
  INFO      — noteworthy but not suspicious
  WARNING   — suspicious behaviour, needs attention
  CRITICAL  — strong indicator of malpractice

Alert cooldown prevents the same alert from spamming every frame.
"""

import time
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class Alert:
    code: str           # Unique alert identifier
    message: str        # Human-readable message
    severity: str       # info / warning / critical
    timestamp: float = field(default_factory=time.time)

    @property
    def age(self) -> float:
        return time.time() - self.timestamp

    @property
    def color_bgr(self):
        return {
            "info":     (200, 200, 50),
            "warning":  (0, 165, 255),
            "critical": (0, 50, 255),
        }.get(self.severity, (200, 200, 200))

    @property
    def icon(self):
        return {
            "info":     "[i]",
            "warning":  "[!]",
            "critical": "[X]",
        }.get(self.severity, "[ ]")


# ── Alert definitions ──────────────────────────────────────────────────────────
ALERT_DEFINITIONS = {
    "NO_FACE": Alert(
        code="NO_FACE",
        message="Student not visible — face missing from frame",
        severity="warning",
    ),
    "MULTIPLE_FACES": Alert(
        code="MULTIPLE_FACES",
        message="Multiple faces detected — possible external help",
        severity="critical",
    ),
    "GESTURE_PHONE": Alert(
        code="GESTURE_PHONE",
        message="Phone gesture detected — possible device use",
        severity="critical",
    ),
    "GESTURE_POINTING": Alert(
        code="GESTURE_POINTING",
        message="Pointing gesture — possible copying from nearby student",
        severity="warning",
    ),
    "GESTURE_OPEN_PALM": Alert(
        code="GESTURE_OPEN_PALM",
        message="Open palm detected — possible signalling",
        severity="warning",
    ),
    "GESTURE_VICTORY": Alert(
        code="GESTURE_VICTORY",
        message="V-sign gesture — possible signalling",
        severity="warning",
    ),
    "GESTURE_THUMBS_UP": Alert(
        code="GESTURE_THUMBS_UP",
        message="Thumbs-up gesture — possible signalling",
        severity="warning",
    ),
}

# Gestures that should trigger alerts
FLAGGED_GESTURES = {
    "PHONE":      "GESTURE_PHONE",
    "POINTING":   "GESTURE_POINTING",
    "OPEN_PALM":  "GESTURE_OPEN_PALM",
    "VICTORY":    "GESTURE_VICTORY",
    "THUMBS_UP":  "GESTURE_THUMBS_UP",
}


class AlertSystem:
    """
    Evaluates each frame's monitoring data and maintains:
      - active_alerts : currently visible alerts (auto-expire)
      - alert_log     : full history of all triggered alerts
    """

    ALERT_DISPLAY_DURATION = 4.0    # Seconds each alert stays on screen
    ALERT_COOLDOWN         = 5.0    # Seconds before same alert can re-trigger

    def __init__(self):
        self.active_alerts: List[Alert] = []
        self.alert_log:     List[Alert] = []
        self._last_triggered: Dict[str, float] = {}

    def evaluate(
        self,
        face_count: int,
        gestures: list,
        absence_duration: float,
        max_faces: int,
        no_face_timeout: float,
    ):
        """Called once per frame with current detection results."""

        # Face count checks
        if face_count == 0 and absence_duration >= no_face_timeout:
            self._trigger("NO_FACE")
        elif face_count > max_faces:
            self._trigger("MULTIPLE_FACES")

        # Gesture checks
        for g in gestures:
            alert_code = FLAGGED_GESTURES.get(g["gesture"])
            if alert_code:
                self._trigger(alert_code)

        # Expire old active alerts
        self.active_alerts = [
            a for a in self.active_alerts
            if a.age < self.ALERT_DISPLAY_DURATION
        ]

    def _trigger(self, code: str):
        """Trigger an alert if not in cooldown."""
        now = time.time()
        last = self._last_triggered.get(code, 0)

        if now - last < self.ALERT_COOLDOWN:
            return  # Still in cooldown

        template = ALERT_DEFINITIONS.get(code)
        if not template:
            return

        alert = Alert(
            code=template.code,
            message=template.message,
            severity=template.severity,
        )
        self.active_alerts.append(alert)
        self.alert_log.append(alert)
        self._last_triggered[code] = now

        print(f"[ALERT] {alert.icon} {alert.severity.upper()} — {alert.message}")

    def reset(self):
        """Clear all active alerts (keeps log)."""
        self.active_alerts.clear()
        self._last_triggered.clear()
