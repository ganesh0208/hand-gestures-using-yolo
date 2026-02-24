"""
Action Controller — Maps recognized gestures to screen actions.

Dispatches gesture events to the appropriate action handlers
(mouse, keyboard, scroll, media, slides).
"""

import time
from typing import Dict, Any, Optional, Callable
from config import load_gesture_map, load_settings


class ActionController:
    """
    Central dispatcher that maps gesture names to action handlers.
    Loads mappings from config/gestures.yaml and routes to action modules.
    """

    def __init__(self, mode: str = "default"):
        self._gesture_config = load_gesture_map()
        self._settings = load_settings()
        self._mode = mode
        self._action_handlers: Dict[str, Callable] = {}
        self._enabled = self._settings.get("actions", {}).get("enabled", True)
        self._safe_mode = self._settings.get("actions", {}).get("safe_mode", True)
        self._last_action_time = 0.0

        # Action history for dashboard
        self._action_history = []

        # Register all action handlers
        self._register_handlers()

    def _register_handlers(self):
        """Register all available action handlers."""
        from actions.mouse_actions import MouseActions
        from actions.keyboard_actions import KeyboardActions
        from actions.scroll_actions import ScrollActions
        from actions.media_actions import MediaActions
        from actions.slide_actions import SlideActions

        mouse = MouseActions(
            speed=self._settings.get("actions", {}).get("cursor_speed", 1.5),
            smoothing=self._settings.get("gesture", {}).get("cursor_smoothing", 0.7)
        )
        keyboard = KeyboardActions()
        scroll = ScrollActions(
            speed=self._settings.get("actions", {}).get("scroll_speed", 3)
        )
        media = MediaActions()
        slide = SlideActions()

        self._action_handlers = {
            # Mouse actions
            "move_cursor": mouse.move_cursor,
            "left_click": mouse.left_click,
            "right_click": mouse.right_click,
            "double_click": mouse.double_click,
            "drag": mouse.drag,

            # Keyboard actions
            "key_press": keyboard.key_press,
            "key_combo": keyboard.key_combo,
            "alt_tab": keyboard.alt_tab,

            # Scroll actions
            "scroll_up": scroll.scroll_up,
            "scroll_down": scroll.scroll_down,
            "zoom_in": scroll.zoom_in,
            "zoom_out": scroll.zoom_out,

            # Media actions
            "media_play_pause": media.play_pause,
            "media_next": media.next_track,
            "media_previous": media.prev_track,
            "volume_up": media.volume_up,
            "volume_down": media.volume_down,

            # Slide actions
            "navigate_forward": slide.next_slide,
            "navigate_back": slide.prev_slide,

            # System actions
            "toggle_control": self._toggle_control,
            "screenshot": self._take_screenshot,
        }

    def execute(
        self,
        gesture_name: str,
        hand_data: Any = None,
        frame_shape: tuple = (720, 1280)
    ) -> Optional[str]:
        """
        Execute the action mapped to a gesture.

        Args:
            gesture_name: Name of the detected gesture (e.g., 'fist', 'swipe_left')
            hand_data: HandData object for gestures that need positional info
            frame_shape: (height, width) of the camera frame

        Returns:
            Description of the executed action, or None
        """
        if not self._enabled:
            return None

        # Get gesture config
        gestures = self._gesture_config.get("gestures", {})
        gesture_cfg = gestures.get(gesture_name, {})

        if not gesture_cfg:
            return None

        # Check for mode overrides
        if self._mode != "default":
            modes = self._gesture_config.get("modes", {})
            mode_cfg = modes.get(self._mode, {}).get("overrides", {})
            if gesture_name in mode_cfg:
                gesture_cfg = {**gesture_cfg, **mode_cfg[gesture_name]}

        action_name = gesture_cfg.get("action", "")
        params = gesture_cfg.get("params", {})

        # Look up handler
        handler = self._action_handlers.get(action_name)
        if handler is None:
            return None

        # Execute the action
        try:
            if action_name == "move_cursor" and hand_data:
                # Cursor movement needs hand position and frame dimensions
                handler(hand_data, frame_shape, **params)
                action_desc = "Moving cursor"
            else:
                handler(**params)
                action_desc = f"Executed: {gesture_cfg.get('label', gesture_name)}"

            # Log action
            self._action_history.append({
                "gesture": gesture_name,
                "action": action_name,
                "label": gesture_cfg.get("label", gesture_name),
                "icon": gesture_cfg.get("icon", ""),
                "time": time.time()
            })

            # Keep history bounded
            if len(self._action_history) > 100:
                self._action_history = self._action_history[-50:]

            self._last_action_time = time.time()
            return action_desc

        except Exception as e:
            print(f"[ACTION ERROR] {action_name}: {e}")
            return None

    def set_mode(self, mode: str):
        """Switch the gesture mode (default, presentation, media, browsing)."""
        self._mode = mode
        print(f"[MODE] Switched to: {mode}")

    def set_enabled(self, enabled: bool):
        """Enable or disable action execution."""
        self._enabled = enabled

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def current_mode(self) -> str:
        return self._mode

    @property
    def action_history(self) -> list:
        return self._action_history

    def _toggle_control(self, **kwargs):
        """Toggle the action controller on/off."""
        self._enabled = not self._enabled
        state = "ENABLED" if self._enabled else "DISABLED"
        print(f"[SYSTEM] Gesture control {state}")

    def _take_screenshot(self, save_path: str = "screenshots/", **kwargs):
        """Take a screenshot."""
        import pyautogui
        import os
        os.makedirs(save_path, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(save_path, f"screenshot_{timestamp}.png")
        pyautogui.screenshot(filepath)
        print(f"[SCREENSHOT] Saved: {filepath}")
