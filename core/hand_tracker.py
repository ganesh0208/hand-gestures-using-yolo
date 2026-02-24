"""
Hand Tracker Module — MediaPipe Tasks API-based hand landmark detection.

Uses the new MediaPipe Tasks API (0.10.x+) with HandLandmarker
to extract 21 3D landmarks per hand from video frames.
Provides utility methods for finger state detection and landmark analysis.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from typing import List, Optional, Tuple
from dataclasses import dataclass, field


# Landmark indices for key points
class LandmarkID:
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20

    # Finger tip and pip landmark pairs (for checking if finger is up)
    FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
    FINGER_PIPS = [THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
    FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


# Hand connections for drawing (matching MediaPipe's standard connections)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle  
    (0, 13), (13, 14), (14, 15), (15, 16),# Ring
    (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (5, 9), (9, 13), (13, 17),            # Palm
]


@dataclass
class HandData:
    """Processed hand detection data."""
    landmarks: list                             # List of (x, y, z) normalized landmarks
    pixel_landmarks: list                       # List of (x, y) pixel coordinates
    handedness: str                             # 'Left' or 'Right'
    confidence: float                           # Detection confidence
    fingers_up: List[bool] = field(default_factory=list)  # [thumb, index, middle, ring, pinky]
    finger_count: int = 0                       # Number of fingers extended
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # Bounding box (x1, y1, x2, y2)
    center: Tuple[int, int] = (0, 0)            # Center of hand


class HandTracker:
    """MediaPipe Tasks API-based hand landmark tracker with finger state detection."""

    def __init__(
        self,
        max_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.6,
        model_complexity: int = 1
    ):
        # Find model file
        model_path = self._find_model()

        # Configure HandLandmarker options
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._landmarker = HandLandmarker.create_from_options(options)
        self._frame_shape = (0, 0)
        print(f"[HAND TRACKER] Initialized with model: {model_path}")

    def _find_model(self) -> str:
        """Find the hand_landmarker.task model file."""
        # Check multiple possible locations
        candidates = [
            os.path.join("models", "hand_landmarker.task"),
            "hand_landmarker.task",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "models", "hand_landmarker.task"),
        ]

        for path in candidates:
            if os.path.exists(path):
                return path

        # Try to download it
        print("[HAND TRACKER] Model not found. Downloading hand_landmarker.task...")
        model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        os.makedirs(model_dir, exist_ok=True)
        target_path = os.path.join(model_dir, "hand_landmarker.task")

        try:
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            urllib.request.urlretrieve(url, target_path)
            print(f"[HAND TRACKER] Downloaded model to {target_path}")
            return target_path
        except Exception as e:
            raise FileNotFoundError(
                f"Cannot find or download hand_landmarker.task model: {e}\n"
                "Please download it manually from:\n"
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task\n"
                "and place it in the 'models/' directory."
            )

    def process(self, frame: np.ndarray) -> List[HandData]:
        """
        Process a BGR frame and return detected hand data.

        Args:
            frame: BGR image from OpenCV

        Returns:
            List of HandData objects, one per detected hand
        """
        h, w, _ = frame.shape
        self._frame_shape = (h, w)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run detection
        results = self._landmarker.detect(mp_image)

        hands_data = []

        if results.hand_landmarks:
            for idx, hand_landmarks in enumerate(results.hand_landmarks):
                # Get handedness
                handedness = "Right"
                confidence = 0.0
                if results.handedness and idx < len(results.handedness):
                    hand_info = results.handedness[idx]
                    if hand_info:
                        handedness = hand_info[0].category_name
                        confidence = hand_info[0].score

                # Extract normalized and pixel landmarks
                landmarks = []
                pixel_landmarks = []
                for lm in hand_landmarks:
                    landmarks.append((lm.x, lm.y, lm.z))
                    px = int(lm.x * w)
                    py = int(lm.y * h)
                    pixel_landmarks.append((px, py))

                # Create hand data
                hand_data = HandData(
                    landmarks=landmarks,
                    pixel_landmarks=pixel_landmarks,
                    handedness=handedness,
                    confidence=confidence
                )

                # Compute finger states
                hand_data.fingers_up = self._get_fingers_up(landmarks, handedness)
                hand_data.finger_count = sum(hand_data.fingers_up)

                # Compute bounding box
                hand_data.bbox = self._get_bounding_box(pixel_landmarks)

                # Compute center
                x1, y1, x2, y2 = hand_data.bbox
                hand_data.center = ((x1 + x2) // 2, (y1 + y2) // 2)

                hands_data.append(hand_data)

        return hands_data

    def _get_fingers_up(self, landmarks: list, handedness: str) -> List[bool]:
        """
        Determine which fingers are extended.

        Returns list of 5 bools: [thumb, index, middle, ring, pinky]
        """
        fingers = []

        # Thumb — compare x position (different logic for left/right hand)
        thumb_tip = landmarks[LandmarkID.THUMB_TIP]
        thumb_ip = landmarks[LandmarkID.THUMB_IP]

        if handedness == "Right":
            fingers.append(thumb_tip[0] < thumb_ip[0])
        else:
            fingers.append(thumb_tip[0] > thumb_ip[0])

        # Other fingers — compare y position (tip should be above PIP)
        # Note: in image coordinates, y increases downward
        for tip_id, pip_id in zip(
            LandmarkID.FINGER_TIPS[1:],
            LandmarkID.FINGER_PIPS[1:]
        ):
            fingers.append(landmarks[tip_id][1] < landmarks[pip_id][1])

        return fingers

    def _get_bounding_box(
        self, pixel_landmarks: list, padding: int = 20
    ) -> Tuple[int, int, int, int]:
        """Calculate a padded bounding box around the hand landmarks."""
        h, w = self._frame_shape
        x_coords = [p[0] for p in pixel_landmarks]
        y_coords = [p[1] for p in pixel_landmarks]

        x1 = max(0, min(x_coords) - padding)
        y1 = max(0, min(y_coords) - padding)
        x2 = min(w, max(x_coords) + padding)
        y2 = min(h, max(y_coords) + padding)

        return (x1, y1, x2, y2)

    def draw_landmarks(
        self,
        frame: np.ndarray,
        hand_data: HandData,
        draw_connections: bool = True,
        draw_bbox: bool = True,
        draw_finger_state: bool = True
    ) -> np.ndarray:
        """
        Draw hand landmarks, connections, and annotations on a frame.

        Args:
            frame: BGR image to draw on
            hand_data: HandData object with landmark info
            draw_connections: Whether to draw connections between landmarks
            draw_bbox: Whether to draw bounding box
            draw_finger_state: Whether to draw finger up/down indicators

        Returns:
            Annotated frame
        """
        # Draw landmarks
        for i, (px, py) in enumerate(hand_data.pixel_landmarks):
            color = (0, 255, 0) if i in LandmarkID.FINGER_TIPS else (255, 144, 30)
            radius = 6 if i in LandmarkID.FINGER_TIPS else 3
            cv2.circle(frame, (px, py), radius, color, -1)

        if draw_connections:
            for conn in HAND_CONNECTIONS:
                start = hand_data.pixel_landmarks[conn[0]]
                end = hand_data.pixel_landmarks[conn[1]]
                cv2.line(frame, start, end, (255, 255, 255), 2, cv2.LINE_AA)

        if draw_bbox:
            x1, y1, x2, y2 = hand_data.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            label = f"{hand_data.handedness} ({hand_data.finger_count})"
            cv2.putText(
                frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
            )

        if draw_finger_state:
            finger_names = ["T", "I", "M", "R", "P"]
            x_start = hand_data.bbox[0]
            y_start = hand_data.bbox[3] + 25
            for i, (name, is_up) in enumerate(zip(finger_names, hand_data.fingers_up)):
                color = (0, 255, 0) if is_up else (0, 0, 255)
                x = x_start + i * 25
                cv2.circle(frame, (x + 8, y_start), 8, color, -1)
                cv2.putText(
                    frame, name, (x, y_start + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
                )

        return frame

    @staticmethod
    def get_distance(p1: Tuple, p2: Tuple) -> float:
        """Calculate Euclidean distance between two 2D or 3D points."""
        return np.sqrt(sum((a - b) ** 2 for a, b in zip(p1[:2], p2[:2])))

    @staticmethod
    def get_angle(p1: Tuple, p2: Tuple, p3: Tuple) -> float:
        """
        Calculate angle at p2 formed by p1-p2-p3 using 2D coordinates.
        Returns angle in degrees.
        """
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])

        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        return np.degrees(angle)

    def release(self):
        """Release MediaPipe resources."""
        if self._landmarker:
            self._landmarker.close()
