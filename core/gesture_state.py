"""
Gesture State Machine — Manages gesture transitions, debouncing, and cooldowns.

Prevents accidental triggers and ensures robust gesture detection by requiring
a gesture to persist for multiple frames before triggering an action.
"""

import time
from typing import Optional, Dict
from dataclasses import dataclass, field
from core.gesture_recognizer import GestureResult


@dataclass
class GestureState:
    """Tracks the state of a gesture for a single hand."""
    current_gesture: str = "none"
    previous_gesture: str = "none"
    frame_count: int = 0                # How many consecutive frames this gesture held
    first_seen: float = 0.0             # Timestamp when gesture first appeared
    last_triggered: float = 0.0         # Timestamp when action was last triggered
    is_active: bool = False             # Whether the gesture has been "activated"
    confidence_sum: float = 0.0         # Accumulated confidence for averaging


class GestureStateMachine:
    """
    State machine that manages gesture transitions and applies:
    - Debouncing: Gesture must persist for N frames before triggering
    - Cooldown: Minimum time between repeated triggers of same gesture
    - Hysteresis: Prevents flickering between gestures
    """

    def __init__(
        self,
        debounce_frames: int = 3,
        cooldown_ms: float = 500,
    ):
        self.debounce_frames = debounce_frames
        self.cooldown_ms = cooldown_ms / 1000.0  # Convert to seconds

        # State per hand
        self._states: Dict[str, GestureState] = {
            "Left": GestureState(),
            "Right": GestureState()
        }

        # Master control — always True, toggled by SPACE key only
        self.system_active = True

    def update(self, gesture_result: GestureResult) -> Optional[str]:
        """
        Update the state machine with a new gesture detection.

        Args:
            gesture_result: GestureResult from the gesture recognizer

        Returns:
            The gesture name to trigger, or None if no action should be taken
        """
        hand = gesture_result.handedness
        gesture = gesture_result.gesture_name
        now = time.time()
        state = self._states[hand]

        # If system is not active, don't trigger any gestures
        if not self.system_active:
            return None

        # Dynamic gestures bypass debouncing (they have their own detection logic)
        if gesture_result.is_dynamic:
            if now - state.last_triggered > self.cooldown_ms:
                state.last_triggered = now
                state.current_gesture = gesture
                state.frame_count = 0
                return gesture
            return None

        # === Static Gesture State Transitions ===

        if gesture == state.current_gesture:
            # Same gesture continuing — increment frame count
            state.frame_count += 1
            state.confidence_sum += gesture_result.confidence
        else:
            # New gesture detected — reset state
            state.previous_gesture = state.current_gesture
            state.current_gesture = gesture
            state.frame_count = 1
            state.first_seen = now
            state.confidence_sum = gesture_result.confidence
            state.is_active = False

        # Check if gesture passes debounce threshold
        if (
            state.frame_count >= self.debounce_frames
            and not state.is_active
            and gesture != "none"
            and gesture != "unknown"
        ):
            # Check cooldown
            if now - state.last_triggered > self.cooldown_ms:
                state.is_active = True
                state.last_triggered = now
                return gesture

        return None

    def get_state(self, handedness: str = "Right") -> GestureState:
        """Get the current state for a specific hand."""
        return self._states.get(handedness, GestureState())

    def get_avg_confidence(self, handedness: str = "Right") -> float:
        """Get the average confidence for the current gesture."""
        state = self._states.get(handedness, GestureState())
        if state.frame_count > 0:
            return state.confidence_sum / state.frame_count
        return 0.0

    def reset(self):
        """Reset all states."""
        for key in self._states:
            self._states[key] = GestureState()
        self.system_active = True
