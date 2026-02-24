# =====================================================
# Gesture-Controlled Gaming System — Implementation Plan
# =====================================================
# Extension of the Gesture-Based Screen Control System
# for real-time gaming with Hill Climb Racing integration
# =====================================================

## 🏗️ High-Level System Architecture

```
                    ┌──────────────────────────────────────────────────┐
                    │              GAME MODE PIPELINE                  │
                    │                                                  │
  ┌────────┐       │  ┌──────────┐    ┌──────────────┐               │
  │ Webcam │──────►│  │ MediaPipe│───►│   Gesture    │               │
  │  Feed  │       │  │  Hands   │    │  Classifier  │               │
  └────────┘       │  └──────────┘    └──────┬───────┘               │
                    │                         │                        │
                    │              ┌──────────▼───────────┐           │
                    │              │   Gesture Smoother   │           │
                    │              │  (Debounce + Buffer) │           │
                    │              └──────────┬───────────┘           │
                    │                         │                        │
                    │              ┌──────────▼───────────┐           │
                    │              │   Game Controller    │           │
                    │              │  (keyDown / keyUp)   │◄── Game   │
                    │              │  Continuous Holding   │   Profile │
                    │              └──────────┬───────────┘           │
                    │                         │                        │
                    │              ┌──────────▼───────────┐           │
                    │              │   Keyboard Events    │           │
                    │              │   (pynput/ctypes)    │           │
                    │              └──────────┬───────────┘           │
                    └──────────────────────────┼───────────────────────┘
                                               │
                                               ▼
                                    ┌────────────────┐
                                    │  Hill Climb     │
                                    │  Racing Game    │
                                    └────────────────┘
```

## 🎮 Gesture-to-Key Mapping (Hill Climb Racing)

| Gesture        | Key Action          | Game Effect     | Type       |
|---------------|--------------------|--------------------|------------|
| ✊ Fist         | HOLD Right Arrow    | Accelerate (Gas)   | Continuous |
| 🖐️ Open Palm   | HOLD Left Arrow     | Brake / Reverse    | Continuous |
| 👍 Thumbs Up   | Tap Up Arrow        | Boost / Lean Fwd   | Single     |
| ✌️ Peace        | Tap Space           | Pause              | Single     |
| No Hand        | Release ALL keys    | Coast / Idle       | Release    |

## 📁 New Files / Changes

```
hand-gestures/
├── game_mode.py                    ← NEW: Dedicated game launcher
├── config/
│   └── game_profiles.yaml          ← NEW: Game-specific configs
├── actions/
│   └── game_controller.py          ← NEW: Continuous key holding logic
├── core/
│   └── gesture_smoother.py         ← NEW: Gaming-optimized smoothing
└── (existing files stay unchanged)
```

## 🔑 Critical Design Decisions

### 1. Continuous Key Holding (keyDown/keyUp)
- Use `pynput` for precise key state control
- Track which keys are currently held DOWN
- Release keys IMMEDIATELY when gesture changes
- Never use `press()` — always use `keyDown()`/`keyUp()` pairs

### 2. Gesture Smoothing for Gaming
- Sliding window of N frames (default: 5)
- Majority voting: gesture must win >60% of recent frames
- Hysteresis: current gesture gets a small bonus to prevent flicker
- Result: smooth, stable input without lag

### 3. Ultra-Low Latency
- Skip YOLO in game mode (MediaPipe only = ~15ms vs ~40ms)
- Process EVERY frame (no frame skipping)
- Minimal overlay drawing
- Direct keyboard injection via ctypes (Windows)

## 🎯 Performance Targets

| Metric              | Target   |
|---------------------|----------|
| Pipeline FPS        | 25-35    |
| Gesture Latency     | < 100ms  |
| Key Response Time   | < 50ms   |
| Input Stability     | No flicker for 2+ seconds |
