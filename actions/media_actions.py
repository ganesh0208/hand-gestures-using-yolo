"""
Media Actions — Controls media playback (play/pause, volume, track navigation).

Uses platform-specific virtual key codes for media control on Windows.
"""

import platform

# Use pynput for media key support
try:
    from pynput.keyboard import Controller, Key
    _keyboard = Controller()
    _HAS_PYNPUT = True
except ImportError:
    _HAS_PYNPUT = False
    import pyautogui


class MediaActions:
    """Media playback control handler."""

    def play_pause(self, **kwargs):
        """Toggle play/pause for media."""
        if _HAS_PYNPUT:
            _keyboard.press(Key.media_play_pause)
            _keyboard.release(Key.media_play_pause)
        else:
            pyautogui.press("playpause")
        print("[MEDIA] Play/Pause")

    def next_track(self, **kwargs):
        """Skip to next track."""
        if _HAS_PYNPUT:
            _keyboard.press(Key.media_next)
            _keyboard.release(Key.media_next)
        else:
            pyautogui.press("nexttrack")
        print("[MEDIA] Next Track")

    def prev_track(self, **kwargs):
        """Go to previous track."""
        if _HAS_PYNPUT:
            _keyboard.press(Key.media_previous)
            _keyboard.release(Key.media_previous)
        else:
            pyautogui.press("prevtrack")
        print("[MEDIA] Previous Track")

    def volume_up(self, amount: int = 5, **kwargs):
        """Increase system volume."""
        if _HAS_PYNPUT:
            for _ in range(amount):
                _keyboard.press(Key.media_volume_up)
                _keyboard.release(Key.media_volume_up)
        else:
            for _ in range(amount):
                pyautogui.press("volumeup")
        print(f"[MEDIA] Volume Up (+{amount})")

    def volume_down(self, amount: int = 5, **kwargs):
        """Decrease system volume."""
        if _HAS_PYNPUT:
            for _ in range(amount):
                _keyboard.press(Key.media_volume_down)
                _keyboard.release(Key.media_volume_down)
        else:
            for _ in range(amount):
                pyautogui.press("volumedown")
        print(f"[MEDIA] Volume Down (-{amount})")

    def mute(self, **kwargs):
        """Toggle mute."""
        if _HAS_PYNPUT:
            _keyboard.press(Key.media_volume_mute)
            _keyboard.release(Key.media_volume_mute)
        else:
            pyautogui.press("volumemute")
        print("[MEDIA] Mute Toggle")
