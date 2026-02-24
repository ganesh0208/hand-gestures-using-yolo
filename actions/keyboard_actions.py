"""
Keyboard Actions — Handles key presses, combos, and shortcuts.
"""

import pyautogui
from typing import List


class KeyboardActions:
    """Keyboard control handler for key presses and combos."""

    def key_press(self, key: str = "space", **kwargs):
        """Press a single key."""
        pyautogui.press(key)
        print(f"[KEYBOARD] Pressed: {key}")

    def key_combo(self, keys: List[str] = None, **kwargs):
        """Press a key combination (e.g., Ctrl+C)."""
        if keys is None:
            return
        pyautogui.hotkey(*keys)
        print(f"[KEYBOARD] Combo: {'+'.join(keys)}")

    def alt_tab(self, **kwargs):
        """Switch windows with Alt+Tab."""
        pyautogui.hotkey("alt", "tab")
        print("[KEYBOARD] Alt+Tab")

    def type_text(self, text: str = "", **kwargs):
        """Type a string of text."""
        pyautogui.typewrite(text, interval=0.02)
        print(f"[KEYBOARD] Typed: {text}")
