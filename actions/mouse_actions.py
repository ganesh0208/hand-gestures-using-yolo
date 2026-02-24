"""
Mouse Actions — Controls cursor movement, clicking, and dragging.

Uses PyAutoGUI with exponential smoothing for fluid cursor movement.
"""

import pyautogui
import time
from typing import Tuple

# Disable PyAutoGUI's failsafe pause for low latency
pyautogui.PAUSE = 0.01
pyautogui.FAILSAFE = True  # Move mouse to corner to abort


class MouseActions:
    """Mouse control handler with smooth cursor movement."""

    def __init__(self, speed: float = 1.5, smoothing: float = 0.7):
        self.speed = speed
        self.smoothing = smoothing

        # Screen dimensions
        self.screen_w, self.screen_h = pyautogui.size()

        # Smoothed cursor position
        self._smooth_x = self.screen_w / 2
        self._smooth_y = self.screen_h / 2

        # Drag state
        self._dragging = False

    def move_cursor(
        self,
        hand_data,
        frame_shape: Tuple[int, int] = (720, 1280),
        smooth: bool = True,
        **kwargs
    ):
        """
        Move the cursor based on index finger tip position.

        Maps the finger position from camera coordinates to screen coordinates
        with exponential smoothing for fluid movement.

        Args:
            hand_data: HandData with pixel_landmarks
            frame_shape: (height, width) of the camera frame
            smooth: Whether to apply smoothing
        """
        # Get index finger tip in pixel coordinates
        index_tip = hand_data.pixel_landmarks[8]  # INDEX_TIP = 8

        frame_h, frame_w = frame_shape

        # Map camera coordinates to screen coordinates
        # Use a reduced region of the camera frame for better control
        margin_x = int(frame_w * 0.15)
        margin_y = int(frame_h * 0.15)

        # Clamp finger position to the active region
        fx = max(margin_x, min(frame_w - margin_x, index_tip[0]))
        fy = max(margin_y, min(frame_h - margin_y, index_tip[1]))

        # Normalize to 0-1 range within the active region
        norm_x = (fx - margin_x) / (frame_w - 2 * margin_x)
        norm_y = (fy - margin_y) / (frame_h - 2 * margin_y)

        # Map to screen coordinates
        target_x = norm_x * self.screen_w
        target_y = norm_y * self.screen_h

        if smooth:
            # Exponential moving average for smoothing
            self._smooth_x = self.smoothing * self._smooth_x + (1 - self.smoothing) * target_x
            self._smooth_y = self.smoothing * self._smooth_y + (1 - self.smoothing) * target_y
            move_x = int(self._smooth_x)
            move_y = int(self._smooth_y)
        else:
            move_x = int(target_x)
            move_y = int(target_y)

        # Clamp to screen bounds
        move_x = max(0, min(self.screen_w - 1, move_x))
        move_y = max(0, min(self.screen_h - 1, move_y))

        pyautogui.moveTo(move_x, move_y, _pause=False)

    def left_click(self, **kwargs):
        """Perform a left click at current cursor position."""
        pyautogui.click()
        print("[MOUSE] Left click")

    def right_click(self, **kwargs):
        """Perform a right click at current cursor position."""
        pyautogui.rightClick()
        print("[MOUSE] Right click")

    def double_click(self, **kwargs):
        """Perform a double click at current cursor position."""
        pyautogui.doubleClick()
        print("[MOUSE] Double click")

    def drag(self, hand_data=None, frame_shape=(720, 1280), **kwargs):
        """Toggle drag mode — hold left button while moving."""
        if not self._dragging:
            pyautogui.mouseDown()
            self._dragging = True
            print("[MOUSE] Drag started")
        else:
            pyautogui.mouseUp()
            self._dragging = False
            print("[MOUSE] Drag ended")

    @property
    def is_dragging(self) -> bool:
        return self._dragging
