"""
Gesture Smoother — Gaming-optimized gesture stabilization.

Uses a sliding window with majority voting and hysteresis
to produce smooth, flicker-free gesture output for gaming.
This prevents rapid gesture changes that would cause
stuttering key inputs during gameplay.
"""

import time
from collections import deque, Counter
from typing import Optional
from dataclasses import dataclass


@dataclass
class SmoothedGesture:
    """Result of gesture smoothing."""
    gesture: str                    # Final smoothed gesture name
    raw_gesture: str                # Original unsmoothed gesture
    confidence: float               # Smoothed confidence
    stable_frames: int              # How many consecutive frames this gesture held
    changed: bool                   # Whether gesture changed this frame


class GestureSmoother:
    """
    Gaming-optimized gesture smoother using majority voting.
    
    Instead of simple debouncing (which adds latency), this uses
    a sliding window that votes on the most likely gesture. The
    current gesture gets a small bonus (hysteresis) to prevent
    flickering between two similar gestures.
    """

    def __init__(
        self,
        window_size: int = 5,
        threshold: float = 0.6,
        hysteresis_bonus: float = 0.15,
        min_confidence: float = 0.70,
        release_delay_ms: float = 150,
    ):
        """
        Args:
            window_size: Number of frames in the sliding window
            threshold: Minimum vote ratio to confirm a gesture (0-1)
            hysteresis_bonus: Extra vote weight for the current gesture
            min_confidence: Minimum detection confidence to accept
            release_delay_ms: Delay before switching to "none" (prevents micro-releases)
        """
        self.window_size = window_size
        self.threshold = threshold
        self.hysteresis_bonus = hysteresis_bonus
        self.min_confidence = min_confidence
        self.release_delay_ms = release_delay_ms / 1000.0

        # Sliding window of recent gestures
        self._window: deque = deque(maxlen=window_size)

        # Current state
        self._current_gesture = "none"
        self._stable_frames = 0
        self._last_non_none_time = 0.0

    def update(self, gesture: str, confidence: float) -> SmoothedGesture:
        """
        Process a new gesture detection and return the smoothed result.

        Args:
            gesture: Detected gesture name
            confidence: Detection confidence (0-1)

        Returns:
            SmoothedGesture with the stabilized gesture
        """
        now = time.time()

        # Filter low-confidence detections
        if confidence < self.min_confidence:
            gesture = "none"

        # Add to sliding window
        self._window.append(gesture)

        # Count votes
        counts = Counter(self._window)
        total = len(self._window)

        # Apply hysteresis bonus to current gesture
        if self._current_gesture in counts and self._current_gesture != "none":
            counts[self._current_gesture] += int(self.hysteresis_bonus * total)

        # Find the winning gesture
        winner, winner_count = counts.most_common(1)[0]
        vote_ratio = winner_count / (total + int(self.hysteresis_bonus * total))

        # Determine the smoothed gesture
        new_gesture = self._current_gesture  # Default: keep current

        if winner == "none":
            # Delay before releasing (prevents micro-releases during gameplay)
            if now - self._last_non_none_time > self.release_delay_ms:
                new_gesture = "none"
        elif vote_ratio >= self.threshold:
            new_gesture = winner

        # Track timing
        if new_gesture != "none":
            self._last_non_none_time = now

        # Check if gesture changed
        changed = new_gesture != self._current_gesture

        if changed:
            self._stable_frames = 1
        else:
            self._stable_frames += 1

        self._current_gesture = new_gesture

        return SmoothedGesture(
            gesture=new_gesture,
            raw_gesture=gesture,
            confidence=confidence,
            stable_frames=self._stable_frames,
            changed=changed
        )

    @property
    def current_gesture(self) -> str:
        return self._current_gesture

    def reset(self):
        """Reset the smoother state."""
        self._window.clear()
        self._current_gesture = "none"
        self._stable_frames = 0
