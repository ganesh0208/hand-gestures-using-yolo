"""
Game Controller — Handles continuous key holding for gaming.

Unlike desktop gesture control (single key taps), gaming requires
keys to be HELD DOWN continuously while a gesture is active, and
RELEASED immediately when the gesture changes.

Uses Windows SendInput API with both VK codes AND scan codes
for maximum game compatibility, including DirectInput games.
"""

import time
import ctypes
from typing import Dict, Set
from ctypes import wintypes


# ===== Windows SendInput structures =====
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD)
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT)
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", INPUT_UNION)
    ]


# Key definitions: (virtual_key_code, scan_code, is_extended)
KEY_MAP = {
    "left":   (0x25, 0x4B, True),
    "up":     (0x26, 0x48, True),
    "right":  (0x27, 0x4D, True),
    "down":   (0x28, 0x50, True),
    "space":  (0x20, 0x39, False),
    "enter":  (0x0D, 0x1C, False),
    "escape": (0x1B, 0x01, False),
    "w":      (0x57, 0x11, False),
    "a":      (0x41, 0x1E, False),
    "s":      (0x53, 0x1F, False),
    "d":      (0x44, 0x20, False),
}

SendInput = ctypes.windll.user32.SendInput


def _send_key(vk: int, scan: int, extended: bool, key_up: bool):
    """Send a single key event via Windows SendInput API."""
    extra = ctypes.c_ulong(0)
    
    flags = 0
    if extended:
        flags |= KEYEVENTF_EXTENDEDKEY
    if key_up:
        flags |= KEYEVENTF_KEYUP

    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.union.ki = KEYBDINPUT(
        wVk=vk,
        wScan=scan,
        dwFlags=flags,
        time=0,
        dwExtraInfo=ctypes.pointer(extra)
    )

    result = SendInput(1, ctypes.pointer(inp), ctypes.sizeof(inp))

    # Also send a scan-code-based event for DirectInput / game compatibility
    flags_sc = KEYEVENTF_SCANCODE
    if extended:
        flags_sc |= KEYEVENTF_EXTENDEDKEY
    if key_up:
        flags_sc |= KEYEVENTF_KEYUP

    inp_sc = INPUT()
    inp_sc.type = INPUT_KEYBOARD
    inp_sc.union.ki = KEYBDINPUT(
        wVk=0,          # Must be 0 for pure scan code events
        wScan=scan,
        dwFlags=flags_sc,
        time=0,
        dwExtraInfo=ctypes.pointer(extra)
    )
    SendInput(1, ctypes.pointer(inp_sc), ctypes.sizeof(inp_sc))

    return result


class GameController:
    """
    Handles continuous key press/release for gaming.
    
    Tracks which keys are currently held down and manages
    state transitions between gestures.
    """

    def __init__(self, use_directinput: bool = True):
        self._use_directinput = use_directinput
        self._held_keys: Set[str] = set()
        self._gesture_key_map: Dict[str, dict] = {}
        self._current_gesture = "none"
        self._action_log = []
        self._last_resend_time = 0.0  # For periodic key re-sending

        # Fallback: pynput (for browser games)
        if not use_directinput:
            from pynput.keyboard import Key, Controller as KeyController
            self._keyboard = KeyController()
            self._pynput_keys = {
                "left": Key.left, "up": Key.up,
                "right": Key.right, "down": Key.down,
                "space": Key.space, "enter": Key.enter,
                "escape": Key.esc,
            }

    def load_profile(self, profile_config: dict):
        """Load a game profile's gesture-to-key mappings."""
        self._gesture_key_map = profile_config.get("gestures", {})
        print(f"[GAME] Loaded {len(self._gesture_key_map)} gesture mappings")
        for gesture, cfg in self._gesture_key_map.items():
            print(f"  {cfg.get('label', gesture):12s} → {cfg['key']:8s} ({cfg['type']})")

    def update(self, gesture: str, changed: bool):
        """
        Update key states based on the current gesture.
        Called every frame.
        """
        if changed:
            # Release all currently held keys first
            self._release_all_held()

            if gesture == "none" or gesture not in self._gesture_key_map:
                self._current_gesture = gesture
                return

            # Apply new gesture
            mapping = self._gesture_key_map[gesture]
            key = mapping["key"]
            key_type = mapping["type"]
            label = mapping.get("label", gesture)

            if key_type == "hold":
                self._press_key(key)
                self._held_keys.add(key)
                self._last_resend_time = time.time()
                self._log_action(f"HOLD {key.upper()}", label)
                print(f"    [KEY] Pressing DOWN: {key.upper()}")

            elif key_type == "tap":
                self._press_key(key)
                time.sleep(0.08)
                self._release_key(key)
                self._log_action(f"TAP {key.upper()}", label)
                print(f"    [KEY] Tapped: {key.upper()}")

            self._current_gesture = gesture

        else:
            # Periodically re-send held keys to keep them active
            # Some games (browser/Electron) lose key state without periodic re-sends
            if self._held_keys and time.time() - self._last_resend_time > 0.1:
                for key in self._held_keys:
                    self._press_key(key)
                self._last_resend_time = time.time()

    def _press_key(self, key_name: str):
        """Press (hold down) a key."""
        if self._use_directinput:
            key_info = KEY_MAP.get(key_name)
            if key_info:
                vk, scan, extended = key_info
                result = _send_key(vk, scan, extended, key_up=False)
                if result == 0:
                    print(f"    [WARN] SendInput returned 0 for {key_name} — may need admin")
            else:
                print(f"    [WARN] Unknown key: {key_name}")
        else:
            k = self._pynput_keys.get(key_name, key_name)
            self._keyboard.press(k)

    def _release_key(self, key_name: str):
        """Release a key."""
        if self._use_directinput:
            key_info = KEY_MAP.get(key_name)
            if key_info:
                vk, scan, extended = key_info
                _send_key(vk, scan, extended, key_up=True)
        else:
            k = self._pynput_keys.get(key_name, key_name)
            self._keyboard.release(k)

    def _release_all_held(self):
        """Release all currently held keys."""
        for key in list(self._held_keys):
            self._release_key(key)
            print(f"    [KEY] Released: {key.upper()}")
        self._held_keys.clear()

    def _log_action(self, action: str, label: str):
        entry = {"action": action, "label": label, "time": time.time()}
        self._action_log.append(entry)
        if len(self._action_log) > 50:
            self._action_log = self._action_log[-25:]

    @property
    def held_keys(self) -> Set[str]:
        return self._held_keys.copy()

    @property
    def action_log(self) -> list:
        return self._action_log

    def release_all(self):
        """Emergency release all keys."""
        self._release_all_held()
        self._current_gesture = "none"

    def cleanup(self):
        """Release all keys and clean up."""
        self._release_all_held()
        print("[GAME] Released all keys. Game controller stopped.")

    def test_keys(self):
        """Test that key sending works — press and release each mapped key."""
        print("[GAME] Testing key output...")
        for gesture, cfg in self._gesture_key_map.items():
            key = cfg["key"]
            print(f"  Testing {key.upper()}...", end=" ")
            self._press_key(key)
            time.sleep(0.15)
            self._release_key(key)
            print("OK")
            time.sleep(0.2)
        print("[GAME] Key test complete!")
