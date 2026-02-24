# 🖐️ Gesture-Based Screen Control System

> Real-time hand gesture recognition for controlling your computer screen — powered by **MediaPipe**, **YOLOv8**, and **PyAutoGUI**.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10+-orange)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-red)

## 🎯 Overview

This system uses computer vision and machine learning to detect hand gestures in real-time via your webcam and translate them into screen actions — mouse movement, clicks, scrolling, media control, and more.

### Architecture
```
Webcam → MediaPipe Hand Tracking → Gesture Recognition → State Machine → Action Controller → Screen
   ↕              ↕                         ↕
 OpenCV    21 Landmarks/Hand     Static + Dynamic Gestures
   ↕                                        ↕
 YOLOv8 (Optional)              Configurable Mappings (YAML)
```

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone <repo-url>
cd hand-gestures

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the System
```bash
python main.py
```

### 3. Command-Line Options
```bash
python main.py --help

# Run without YOLO (MediaPipe only — faster startup)
python main.py --no-yolo

# Run without executing actions (preview mode)
python main.py --no-actions

# Start in presentation mode
python main.py --mode presentation

# Use a specific camera
python main.py --camera 1
```

## 🖐️ Supported Gestures

| Gesture | Visual | Default Action |
|---------|--------|----------------|
| Open Palm | 🖐️ | Toggle System On/Off |
| Fist | ✊ | Left Click |
| Point | 👆 | Move Cursor |
| Peace / V | ✌️ | Right Click |
| Thumbs Up | 👍 | Volume Up |
| Thumbs Down | 👎 | Volume Down |
| OK Sign | 👌 | Screenshot |
| Three Fingers | 🤟 | Alt+Tab |
| Swipe Left | 👈 | Navigate Back |
| Swipe Right | 👉 | Navigate Forward |
| Swipe Up | ☝️ | Scroll Up |
| Swipe Down | 👇 | Scroll Down |
| Pinch In | 🤏 | Zoom Out |
| Pinch Out | 🖖 | Zoom In |

## 🎮 Modes

Switch modes with the **M** key:

| Mode | Description |
|------|-------------|
| **Default** | General computer control |
| **Presentation** | Slide navigation (left/right arrows) |
| **Media** | Play/pause, skip tracks, volume |
| **Browsing** | Browser forward/back navigation |

## ⌨️ Keyboard Controls

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `M` | Cycle mode |
| `SPACE` | Pause / Resume gesture control |
| `D` | Toggle debug visualization |
| `Y` | Toggle YOLO detection |

## 📁 Project Structure

```
hand-gestures/
├── main.py                    # Entry point
├── config/
│   ├── settings.yaml          # Application settings
│   └── gestures.yaml          # Gesture → action mappings
├── core/
│   ├── camera.py              # Threaded webcam capture
│   ├── hand_tracker.py        # MediaPipe hand tracking
│   ├── gesture_recognizer.py  # Gesture classification engine
│   ├── gesture_state.py       # State machine (debounce, cooldown)
│   ├── action_controller.py   # Gesture → action router
│   └── utils.py               # Drawing & display utilities
├── actions/
│   ├── mouse_actions.py       # Cursor control
│   ├── keyboard_actions.py    # Key presses
│   ├── scroll_actions.py      # Scrolling & zoom
│   ├── media_actions.py       # Media playback
│   └── slide_actions.py       # Presentation slides
├── models/yolo/
│   ├── gesture_detector.py    # YOLOv8 inference wrapper
│   └── train_gesture_model.py # Model training script
├── scripts/
│   └── collect_data.py        # Data collection tool
└── dashboard/                 # Web dashboard (optional)
```

## ⚙️ Configuration

### Customize Gestures (`config/gestures.yaml`)
```yaml
gestures:
  fist:
    label: "Fist"
    action: "left_click"
    params: {}
    icon: "✊"
```

### Adjust Settings (`config/settings.yaml`)
```yaml
gesture:
  cooldown_ms: 500        # Time between repeated gestures
  debounce_frames: 3      # Frames before triggering
  cursor_smoothing: 0.7   # Cursor movement smoothing
```

## 🏋️ Training Custom YOLO Model

### 1. Collect Training Data
```bash
python scripts/collect_data.py --gesture open_palm --count 200
python scripts/collect_data.py --gesture fist --count 200
# ... repeat for each gesture class
```

### 2. Train the Model
```bash
python models/yolo/train_gesture_model.py --epochs 50 --device cpu
```

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not detected | Check `device_id` in `config/settings.yaml` |
| Low FPS | Reduce resolution, disable YOLO (`--no-yolo`) |
| Gestures not triggering | Adjust `debounce_frames` and `cooldown_ms` |
| Cursor jittery | Increase `cursor_smoothing` (closer to 1.0) |

## 📜 License

MIT License — use for personal projects, portfolios, and demonstrations.
