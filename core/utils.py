"""
Utility functions for the gesture control system.
"""

import cv2
import numpy as np
import time
from typing import Tuple


def draw_info_panel(
    frame: np.ndarray,
    fps: float,
    gesture: str,
    confidence: float,
    mode: str,
    system_active: bool,
    action_text: str = ""
) -> np.ndarray:
    """
    Draw an information overlay panel on the frame.

    Shows FPS, detected gesture, confidence, active mode, and recent action.
    """
    h, w = frame.shape[:2]

    # === Top-left: Status panel ===
    panel_w, panel_h = 320, 180
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # FPS
    fps_color = (0, 255, 0) if fps > 20 else (0, 255, 255) if fps > 10 else (0, 0, 255)
    cv2.putText(frame, f"FPS: {fps:.0f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)

    # Gesture
    cv2.putText(frame, f"Gesture: {gesture}", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Confidence
    conf_text = f"Confidence: {confidence:.0%}"
    cv2.putText(frame, conf_text, (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # Confidence bar
    bar_w = int(250 * confidence)
    bar_color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255)
    cv2.rectangle(frame, (20, 108), (20 + bar_w, 118), bar_color, -1)
    cv2.rectangle(frame, (20, 108), (270, 118), (100, 100, 100), 1)

    # Mode
    cv2.putText(frame, f"Mode: {mode}", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 100), 2)

    # System state
    state_text = "ACTIVE" if system_active else "PAUSED"
    state_color = (0, 255, 0) if system_active else (0, 0, 255)
    cv2.putText(frame, f"System: {state_text}", (20, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)

    # === Bottom: Action text ===
    if action_text:
        text_size = cv2.getTextSize(action_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h - 40

        # Background
        overlay2 = frame.copy()
        cv2.rectangle(
            overlay2,
            (text_x - 20, text_y - 35),
            (text_x + text_size[0] + 20, text_y + 15),
            (0, 0, 0), -1
        )
        cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)

        cv2.putText(frame, action_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    # === Top-right: Controls help ===
    help_texts = [
        "Q - Quit",
        "M - Change Mode",
        "SPACE - Pause",
    ]
    for i, text in enumerate(help_texts):
        cv2.putText(frame, text, (w - 200, 30 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    return frame


def draw_gesture_indicator(
    frame: np.ndarray,
    gesture: str,
    bbox: Tuple[int, int, int, int],
    icon: str = ""
) -> np.ndarray:
    """
    Draw a gesture indicator label above the hand bounding box.
    """
    x1, y1, x2, y2 = bbox
    label = f"{icon} {gesture}" if icon else gesture

    # Background for label
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    cv2.rectangle(
        frame,
        (x1, y1 - 35),
        (x1 + text_size[0] + 10, y1 - 5),
        (50, 50, 50), -1
    )
    cv2.putText(
        frame, label,
        (x1 + 5, y1 - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 200), 2
    )

    return frame


def create_gradient_background(
    width: int, height: int,
    color1: Tuple[int, int, int] = (20, 20, 40),
    color2: Tuple[int, int, int] = (60, 30, 80)
) -> np.ndarray:
    """Create a vertical gradient background image."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        ratio = y / height
        color = tuple(int(c1 * (1 - ratio) + c2 * ratio) for c1, c2 in zip(color1, color2))
        bg[y, :] = color
    return bg
