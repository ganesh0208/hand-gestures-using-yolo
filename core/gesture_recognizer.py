"""
Gesture Recognizer — Classifies hand pose/motion into named gestures.

Combines MediaPipe landmark analysis with optional YOLO detection
to recognize both static poses and dynamic motions.

IMPROVED: More robust finger detection using angles and distances
instead of simple position checks. Tolerant of thumb flickering.
"""

import time
import numpy as np
from typing import List, Optional, Tuple, Dict
from collections import deque
from dataclasses import dataclass

from core.hand_tracker import HandData, HandTracker, LandmarkID


@dataclass
class GestureResult:
    """Result of gesture recognition for a single hand."""
    gesture_name: str                   # Gesture identifier (matches gestures.yaml keys)
    confidence: float                   # 0.0 - 1.0
    handedness: str                     # 'Left' or 'Right'
    hand_data: HandData                 # Raw hand data
    is_dynamic: bool = False            # Whether this is a motion gesture
    timestamp: float = 0.0             # Detection time


class GestureRecognizer:
    """
    Recognizes hand gestures from landmark data.

    Static gestures: Detected by finger positions and angles.
    Dynamic gestures: Detected by tracking hand movement over time.
    """

    def __init__(
        self,
        swipe_threshold: int = 80,
        pinch_threshold: int = 40,
        history_length: int = 15
    ):
        self.swipe_threshold = swipe_threshold
        self.pinch_threshold = pinch_threshold

        # Motion history per hand (key: handedness)
        self._position_history: Dict[str, deque] = {
            "Left": deque(maxlen=history_length),
            "Right": deque(maxlen=history_length)
        }

        self._last_gesture: Dict[str, str] = {"Left": "none", "Right": "none"}
        self._frame_shape = (720, 1280)  # Will be updated

    def set_frame_shape(self, height: int, width: int):
        """Update frame dimensions for pixel calculations."""
        self._frame_shape = (height, width)

    def recognize(self, hand_data: HandData) -> GestureResult:
        """
        Classify the gesture for a single hand.

        Priority:
        1. Static gestures (finger positions) — faster, more reliable
        2. Dynamic gestures (swipe, pinch) — only when static is ambiguous

        Args:
            hand_data: HandData from hand tracker

        Returns:
            GestureResult with gesture name and confidence
        """
        now = time.time()
        handedness = hand_data.handedness

        # Update position history
        self._position_history[handedness].append({
            "center": hand_data.center,
            "index_tip": hand_data.pixel_landmarks[LandmarkID.INDEX_TIP],
            "thumb_tip": hand_data.pixel_landmarks[LandmarkID.THUMB_TIP],
            "time": now
        })

        # --- Check Static Gestures FIRST (more reliable for gaming) ---
        gesture_name, confidence = self._classify_static_gesture(hand_data)

        # --- If static gesture is "unknown", check dynamic ---
        if gesture_name == "unknown":
            dynamic = self._check_dynamic_gestures(hand_data)
            if dynamic:
                result = GestureResult(
                    gesture_name=dynamic[0],
                    confidence=dynamic[1],
                    handedness=handedness,
                    hand_data=hand_data,
                    is_dynamic=True,
                    timestamp=now
                )
                self._last_gesture[handedness] = dynamic[0]
                return result

        result = GestureResult(
            gesture_name=gesture_name,
            confidence=confidence,
            handedness=handedness,
            hand_data=hand_data,
            is_dynamic=False,
            timestamp=now
        )
        self._last_gesture[handedness] = gesture_name
        return result

    def _get_finger_curl(self, landmarks: list, tip_id: int, pip_id: int, mcp_id: int) -> float:
        """
        Calculate how curled a finger is (0 = fully extended, 1 = fully curled).
        Uses the angle between tip-pip-mcp to determine curl.
        """
        tip = np.array(landmarks[tip_id][:2])
        pip = np.array(landmarks[pip_id][:2])
        mcp = np.array(landmarks[mcp_id][:2])

        # Vector from MCP to PIP and from PIP to TIP
        v1 = pip - mcp
        v2 = tip - pip

        # If finger is extended, tip is farther from MCP than PIP is
        mcp_to_tip = np.linalg.norm(tip - mcp)
        mcp_to_pip = np.linalg.norm(v1)

        if mcp_to_pip < 0.001:
            return 0.5

        ratio = mcp_to_tip / (mcp_to_pip + 0.001)

        # Extended fingers have ratio > 1.5, curled < 1.0
        curl = 1.0 - min(1.0, max(0.0, (ratio - 0.8) / 1.2))
        return curl

    def _is_finger_extended(self, hand: HandData, finger_idx: int) -> bool:
        """
        Robust finger extension check using multiple criteria.
        finger_idx: 0=thumb, 1=index, 2=middle, 3=ring, 4=pinky
        """
        landmarks = hand.landmarks

        if finger_idx == 0:
            # Thumb — special case using distance from palm
            return self._is_thumb_extended(hand)

        # For other fingers: check if tip is above PIP (in y-coordinates)
        # AND check the tip-to-mcp distance vs pip-to-mcp distance
        tip_ids = [4, 8, 12, 16, 20]
        pip_ids = [3, 6, 10, 14, 18]
        mcp_ids = [2, 5, 9, 13, 17]

        tip = landmarks[tip_ids[finger_idx]]
        pip = landmarks[pip_ids[finger_idx]]
        mcp = landmarks[mcp_ids[finger_idx]]

        # Primary check: tip is above PIP (y decreases upward in image coords)
        tip_above_pip = tip[1] < pip[1]

        # Secondary check: tip is farther from wrist than PIP
        wrist = landmarks[0]
        tip_dist = np.sqrt((tip[0]-wrist[0])**2 + (tip[1]-wrist[1])**2)
        pip_dist = np.sqrt((pip[0]-wrist[0])**2 + (pip[1]-wrist[1])**2)
        tip_farther = tip_dist > pip_dist * 0.9

        return tip_above_pip and tip_farther

    def _is_thumb_extended(self, hand: HandData) -> bool:
        """
        Robust thumb extension detection.
        Uses distance-based check: thumb tip should be far from index MCP.
        """
        landmarks = hand.landmarks
        thumb_tip = np.array(landmarks[LandmarkID.THUMB_TIP][:2])
        thumb_ip = np.array(landmarks[LandmarkID.THUMB_IP][:2])
        thumb_mcp = np.array(landmarks[LandmarkID.THUMB_MCP][:2])
        index_mcp = np.array(landmarks[LandmarkID.INDEX_MCP][:2])
        wrist = np.array(landmarks[LandmarkID.WRIST][:2])

        # Distance from thumb tip to index MCP (extended = far apart)
        thumb_to_index = np.linalg.norm(thumb_tip - index_mcp)

        # Distance from thumb MCP to index MCP (reference distance)
        mcp_to_mcp = np.linalg.norm(thumb_mcp - index_mcp)

        # Thumb is extended if thumb tip is significantly farther from palm center
        # than it is when curled
        if mcp_to_mcp < 0.001:
            return False

        ratio = thumb_to_index / mcp_to_mcp
        return ratio > 1.2

    def _is_thumb_extended_lenient(self, hand: HandData) -> bool:
        """
        More lenient thumb extension check for thumbs_up detection.
        Uses multiple criteria and is more forgiving than the strict check.
        This helps catch thumbs_up when the thumb is partially obscured or
        at an angle that makes the strict check fail.
        """
        landmarks = hand.landmarks

        thumb_tip = np.array(landmarks[LandmarkID.THUMB_TIP][:2])
        thumb_ip = np.array(landmarks[LandmarkID.THUMB_IP][:2])
        thumb_mcp = np.array(landmarks[LandmarkID.THUMB_MCP][:2])
        thumb_cmc = np.array(landmarks[LandmarkID.THUMB_CMC][:2])
        index_mcp = np.array(landmarks[LandmarkID.INDEX_MCP][:2])
        wrist = np.array(landmarks[LandmarkID.WRIST][:2])

        # Criterion 1: Thumb tip is farther from wrist than thumb MCP
        tip_to_wrist = np.linalg.norm(thumb_tip - wrist)
        mcp_to_wrist = np.linalg.norm(thumb_mcp - wrist)
        tip_extends = tip_to_wrist > mcp_to_wrist * 1.0

        # Criterion 2: Thumb tip to index MCP distance (lower threshold than strict)
        thumb_to_index = np.linalg.norm(thumb_tip - index_mcp)
        mcp_to_mcp = np.linalg.norm(thumb_mcp - index_mcp)
        ratio_ok = (mcp_to_mcp > 0.001) and (thumb_to_index / mcp_to_mcp > 0.9)

        # Criterion 3: Thumb chain is straightening (tip is extending away from CMC)
        chain_length = (np.linalg.norm(thumb_tip - thumb_ip) +
                        np.linalg.norm(thumb_ip - thumb_mcp) +
                        np.linalg.norm(thumb_mcp - thumb_cmc))
        direct_length = np.linalg.norm(thumb_tip - thumb_cmc)
        straightness = direct_length / (chain_length + 0.001)
        is_straight = straightness > 0.7

        # Need at least 2 of 3 criteria
        return sum([tip_extends, ratio_ok, is_straight]) >= 2

    def _classify_static_gesture(self, hand: HandData) -> Tuple[str, float]:
        """
        Classify a static gesture based on finger states and positions.
        Uses robust multi-criteria finger detection.

        Returns:
            (gesture_name, confidence)
        """
        landmarks = hand.landmarks

        # Get robust finger extension states
        thumb_up = self._is_finger_extended(hand, 0)
        index_up = self._is_finger_extended(hand, 1)
        middle_up = self._is_finger_extended(hand, 2)
        ring_up = self._is_finger_extended(hand, 3)
        pinky_up = self._is_finger_extended(hand, 4)

        # Also check thumb with a more lenient approach for thumbs_up
        thumb_up_lenient = self._is_thumb_extended_lenient(hand)

        fingers = [thumb_up, index_up, middle_up, ring_up, pinky_up]
        count = sum(fingers)

        # Also use the original finger detection for cross-validation
        orig_fingers = hand.fingers_up
        orig_count = hand.finger_count

        # Four-finger state (all non-thumb fingers)
        four_fingers_down = not index_up and not middle_up and not ring_up and not pinky_up

        # === OPEN PALM: All 5 fingers up ===
        if count >= 4 and index_up and middle_up and ring_up:
            # At least 4 fingers (thumb can be ambiguous)
            if count == 5:
                return "open_palm", 0.95
            elif pinky_up:
                return "open_palm", 0.90

        # === THUMBS UP / THUMBS DOWN: Only thumb extended, all other fingers closed ===
        # MUST be checked BEFORE fist, since both have 4 fingers down
        if four_fingers_down and (thumb_up or thumb_up_lenient or orig_fingers[0]):
            thumb_tip_y = landmarks[LandmarkID.THUMB_TIP][1]
            thumb_mcp_y = landmarks[LandmarkID.THUMB_MCP][1]
            wrist_y = landmarks[LandmarkID.WRIST][1]
            index_mcp_y = landmarks[LandmarkID.INDEX_MCP][1]
            palm_center_y = (wrist_y + index_mcp_y) / 2

            # Compute how far the thumb tip is from the palm (distance-based)
            thumb_tip = np.array(landmarks[LandmarkID.THUMB_TIP][:2])
            thumb_mcp = np.array(landmarks[LandmarkID.THUMB_MCP][:2])
            index_mcp = np.array(landmarks[LandmarkID.INDEX_MCP][:2])
            wrist = np.array(landmarks[LandmarkID.WRIST][:2])
            palm_center = (wrist + index_mcp) / 2

            thumb_reach = np.linalg.norm(thumb_tip - palm_center)
            palm_size = np.linalg.norm(index_mcp - wrist)

            # Thumb must extend meaningfully from palm to be a thumbs gesture
            if palm_size > 0.001 and thumb_reach / palm_size > 0.6:
                if thumb_tip_y < index_mcp_y:
                    # Thumb tip is ABOVE the index MCP → thumbs up
                    return "thumbs_up", 0.92
                elif thumb_tip_y > wrist_y:
                    # Thumb tip is BELOW the wrist → thumbs down
                    return "thumbs_down", 0.88
                else:
                    # Thumb is out sideways — more likely thumbs up than fist
                    return "thumbs_up", 0.82

        # === FIST: All fingers closed INCLUDING thumb ===
        if count == 0:
            return "fist", 0.95

        # Fist with thumb slightly ambiguous but all 4 fingers clearly down
        if four_fingers_down and not thumb_up_lenient and not orig_fingers[0]:
            return "fist", 0.90

        # === POINT: Only index finger up ===
        if index_up and not middle_up and not ring_up and not pinky_up:
            return "point", 0.90

        # === PEACE: Index + Middle up ===
        if index_up and middle_up and not ring_up and not pinky_up:
            return "peace", 0.90

        # === THREE FINGERS: Index + Middle + Ring ===
        if index_up and middle_up and ring_up and not pinky_up:
            return "three_fingers", 0.85

        # === PINCH IN: Thumb and index tips touching (instant click gesture) ===
        thumb_tip_px = hand.pixel_landmarks[LandmarkID.THUMB_TIP]
        index_tip_px = hand.pixel_landmarks[LandmarkID.INDEX_TIP]
        pinch_dist = HandTracker.get_distance(thumb_tip_px, index_tip_px)

        # Also check that thumb and index are curling toward each other
        # (not just two extended fingers that happen to cross)
        thumb_ip_px = hand.pixel_landmarks[LandmarkID.THUMB_IP]
        index_pip_px = hand.pixel_landmarks[LandmarkID.INDEX_PIP]
        base_dist = HandTracker.get_distance(thumb_ip_px, index_pip_px)

        if pinch_dist < self.pinch_threshold and base_dist > pinch_dist:
            # High confidence if very close, lower if near threshold
            conf = 0.95 if pinch_dist < self.pinch_threshold * 0.5 else 0.85
            return "pinch_in", conf

        # === OK SIGN: Thumb and index forming a circle, others extended ===
        if self._check_ok_sign(hand):
            return "ok_sign", 0.85

        # === FOUR FINGERS (no thumb): All except thumb ===
        if not thumb_up and index_up and middle_up and ring_up and pinky_up:
            return "open_palm", 0.80  # Treat as open palm variant

        # === Fallback: try to match based on finger count ===
        if count == 0 or orig_count == 0:
            return "fist", 0.70

        if count >= 4:
            return "open_palm", 0.70

        # === Default: Unknown gesture ===
        return "unknown", 0.0

    def _check_ok_sign(self, hand: HandData) -> bool:
        """Check if thumb and index finger form an O shape."""
        thumb_tip = hand.pixel_landmarks[LandmarkID.THUMB_TIP]
        index_tip = hand.pixel_landmarks[LandmarkID.INDEX_TIP]

        distance = HandTracker.get_distance(thumb_tip, index_tip)

        # Thumb and index should be close (touching)
        # Other fingers should be extended
        middle_up = self._is_finger_extended(hand, 2)
        ring_up = self._is_finger_extended(hand, 3)
        pinky_up = self._is_finger_extended(hand, 4)

        return (
            distance < self.pinch_threshold and
            middle_up and ring_up and pinky_up
        )

    def _check_dynamic_gestures(self, hand: HandData) -> Optional[Tuple[str, float]]:
        """
        Check for dynamic (motion-based) gestures by analyzing position history.

        Returns:
            (gesture_name, confidence) or None
        """
        handedness = hand.handedness
        history = self._position_history[handedness]

        if len(history) < 8:
            return None

        # Get recent positions
        recent = list(history)
        start_pos = recent[0]["center"]
        end_pos = recent[-1]["center"]
        time_delta = recent[-1]["time"] - recent[0]["time"]

        if time_delta <= 0 or time_delta > 0.8:
            return None

        dx = end_pos[0] - start_pos[0]
        dy = end_pos[1] - start_pos[1]
        distance = np.sqrt(dx ** 2 + dy ** 2)

        # Must have enough fingers extended for a swipe (open palm or similar)
        if hand.finger_count < 3:
            # --- Check PINCH gestures ---
            pinch = self._check_pinch(hand)
            if pinch:
                return pinch
            return None

        # --- SWIPE Detection ---
        if distance > self.swipe_threshold:
            speed = distance / time_delta  # pixels per second

            if speed < 150:  # Too slow — not a swipe (raised threshold)
                return None

            # Determine direction
            angle = np.degrees(np.arctan2(-dy, dx))  # Negate dy because y is inverted

            if -45 <= angle <= 45:
                gesture = "swipe_right"
            elif 135 <= angle or angle <= -135:
                gesture = "swipe_left"
            elif 45 < angle < 135:
                gesture = "swipe_up"
            elif -135 < angle < -45:
                gesture = "swipe_down"
            else:
                return None

            # Clear history to prevent repeated detection
            self._position_history[handedness].clear()

            confidence = min(1.0, speed / 500)  # Normalize confidence
            return (gesture, confidence)

        return None

    def _check_pinch(self, hand: HandData) -> Optional[Tuple[str, float]]:
        """
        Detect pinch in/out gesture by tracking thumb-index distance over time.
        """
        handedness = hand.handedness
        history = self._position_history[handedness]

        if len(history) < 8:
            return None

        # Current thumb-index distance
        thumb_tip = hand.pixel_landmarks[LandmarkID.THUMB_TIP]
        index_tip = hand.pixel_landmarks[LandmarkID.INDEX_TIP]
        current_dist = HandTracker.get_distance(thumb_tip, index_tip)

        # Historical thumb-index distance
        start_thumb = history[0]["thumb_tip"]
        start_index = history[0]["index_tip"]
        start_dist = HandTracker.get_distance(start_thumb, start_index)

        dist_change = current_dist - start_dist

        if abs(dist_change) > self.pinch_threshold:
            self._position_history[handedness].clear()
            if dist_change < 0:
                return ("pinch_in", 0.80)
            else:
                return ("pinch_out", 0.80)

        return None

    def get_last_gesture(self, handedness: str = "Right") -> str:
        """Get the last detected gesture for a specific hand."""
        return self._last_gesture.get(handedness, "none")

    def reset(self):
        """Reset all gesture tracking state."""
        for key in self._position_history:
            self._position_history[key].clear()
        self._last_gesture = {"Left": "none", "Right": "none"}
