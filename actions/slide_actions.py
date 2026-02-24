"""
Slide Actions — Controls presentation slides (next/previous).
"""

import pyautogui


class SlideActions:
    """Presentation slide control handler."""

    def next_slide(self, key: str = "right", **kwargs):
        """Navigate to next slide."""
        pyautogui.press(key)
        print("[SLIDES] Next slide →")

    def prev_slide(self, key: str = "left", **kwargs):
        """Navigate to previous slide."""
        pyautogui.press(key)
        print("[SLIDES] Previous slide ←")

    def start_presentation(self, **kwargs):
        """Start slideshow (F5 in PowerPoint)."""
        pyautogui.press("f5")
        print("[SLIDES] Start presentation")

    def end_presentation(self, **kwargs):
        """End slideshow (Escape)."""
        pyautogui.press("escape")
        print("[SLIDES] End presentation")
