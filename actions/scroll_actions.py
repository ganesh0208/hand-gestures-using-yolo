"""
Scroll Actions — Handles scrolling and zooming via mouse wheel and key combos.
"""

import pyautogui


class ScrollActions:
    """Scroll and zoom control handler."""

    def __init__(self, speed: int = 3):
        self.speed = speed

    def scroll_up(self, amount: int = 5, **kwargs):
        """Scroll up."""
        pyautogui.scroll(self.speed * amount)
        print(f"[SCROLL] Up ({amount})")

    def scroll_down(self, amount: int = 5, **kwargs):
        """Scroll down."""
        pyautogui.scroll(-self.speed * amount)
        print(f"[SCROLL] Down ({amount})")

    def zoom_in(self, **kwargs):
        """Zoom in using Ctrl + scroll up."""
        pyautogui.keyDown("ctrl")
        pyautogui.scroll(3)
        pyautogui.keyUp("ctrl")
        print("[SCROLL] Zoom in")

    def zoom_out(self, **kwargs):
        """Zoom out using Ctrl + scroll down."""
        pyautogui.keyDown("ctrl")
        pyautogui.scroll(-3)
        pyautogui.keyUp("ctrl")
        print("[SCROLL] Zoom out")
