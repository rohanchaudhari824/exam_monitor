# 🎯 AI-Powered Exam Monitoring System

A real-time exam supervision tool using **Python**, **OpenCV**, and **MediaPipe**.

---

## 📁 Project Structure

```
exam_monitor/
├── exam_monitor.py        # Main entry point — webcam loop & orchestration
├── gesture_recognizer.py  # Rule-based gesture classification (9 gestures)
├── alert_system.py        # Context-aware alert engine with cooldowns & logging
├── dashboard.py           # OpenCV HUD overlay (panels, bars, live indicators)
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the monitor
```bash
python exam_monitor.py
```

### 3. Controls
| Key | Action |
|-----|--------|
| `Q` | Quit the application |
| `R` | Reset active alerts |

---

## ✨ Features

### 👤 Face Detection & Count
- Detects faces using MediaPipe Face Detection
- Triggers **WARNING** if face is absent for 3+ seconds
- Triggers **CRITICAL** if more than 1 face is detected

### 🖐️ Gesture Recognition (9 gestures)
| Gesture | Severity | Exam Concern |
|---------|----------|--------------|
| Open Palm ✋ | Warning | Possible signalling |
| Pointing ☝️ | Warning | Looking at neighbour's paper |
| Phone 🤙 | Critical | Mimicking phone use |
| Victory ✌️ | Warning | Signalling |
| Thumbs Up 👍 | Warning | Signalling |
| Thumbs Down 👎 | Info | — |
| Writing ✍️ | Info | Normal exam behaviour |
| Fist ✊ | Info | — |
| Idle | OK | Hand present, no gesture |

### 🔔 Alert System
- **4-second** on-screen alert display
- **5-second** cooldown prevents spam
- Full session alert log with timestamps
- 3 severity levels: `info`, `warning`, `critical`

### 📊 Live Dashboard (HUD)
- **Top bar**: FPS, session timer, frame count, LIVE indicator
- **Left panel**: Face count with status + gesture list with severity
- **Right panel**: Active alerts with fade-out bars + recent log
- **Bottom strip**: Overall system status line

---

## ⚙️ Configuration

Edit `CONFIG` in `exam_monitor.py`:

```python
CONFIG = {
    "camera_index": 0,               # Change if using external webcam
    "frame_width": 1280,
    "frame_height": 720,
    "max_allowed_faces": 1,          # Raise for group exams
    "no_face_timeout_sec": 3,        # Seconds before "face absent" alert
    "face_detection_confidence": 0.6,
    "hand_detection_confidence": 0.7,
    "hand_tracking_confidence": 0.5,
}
```

---

## 🔮 Extending the Project

Ideas to take this further:

1. **Gaze estimation** — Add head pose estimation to detect eyes leaving the screen
2. **Temporal smoothing** — Buffer last N frames to reduce false positives
3. **Alert export** — Save alert log to CSV/JSON at session end
4. **Multi-camera** — Combine feeds from multiple angles
5. **ML gesture classifier** — Train a small NN on top of MediaPipe landmarks
6. **Anomaly detection** — Autoencoder on landmark sequences to flag unusual behaviour

---

## 🛠️ Tech Stack

| Library | Use |
|---------|-----|
| `opencv-python` | Video capture, drawing, windowing |
| `mediapipe` | Face detection, hand landmark tracking |
| `numpy` | Landmark math, geometric calculations |

---

## 📸 Dashboard Layout

```
┌─────────────────────────────────────────────────────┐
│ AI EXAM MONITOR   FPS:29.8   Session:05:23   LIVE ● │  ← Top bar
├──────────────┬──────────────────────┬───────────────┤
│              │                      │               │
│  DETECTION   │   (webcam feed)      │   ALERTS      │
│  STATUS      │                      │               │
│              │   [face boxes]       │  [active]     │
│  Faces: 1    │   [hand landmarks]   │  [log]        │
│  Hands: 1    │   [gesture labels]   │               │
│              │                      │               │
├──────────────┴──────────────────────┴───────────────┤
│  STATUS: OK — Monitoring normally       Q:Quit R:Reset│
└─────────────────────────────────────────────────────┘
```
