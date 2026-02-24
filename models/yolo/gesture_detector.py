"""
YOLO Gesture Detector — Wrapper for Ultralytics YOLOv8 inference.

Detects hand gestures in video frames using a fine-tuned YOLOv8 model.
Falls back gracefully if no custom model is available.
"""

import os
import cv2
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class Detection:
    """A single YOLO detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]   # (x1, y1, x2, y2) pixel coords
    center: Tuple[int, int]


class GestureDetector:
    """
    YOLOv8-based gesture detector.

    Supports both custom-trained gesture models and the pretrained
    YOLOv8 model for general hand detection.
    """

    # Default class names for custom gesture model
    GESTURE_CLASSES = [
        "open_palm", "fist", "point", "thumbs_up", "thumbs_down",
        "peace", "ok_sign", "three_fingers"
    ]

    # Classes to EXCLUDE from detections (COCO class names)
    EXCLUDED_CLASSES = {"person"}

    def __init__(
        self,
        model_path: str = "models/yolo/weights/gesture_yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "cpu"
    ):
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.model = None
        self._loaded = False
        self._class_names = {}
        self._is_pretrained = False  # Track if using pretrained (COCO) model

    def load(self) -> bool:
        """
        Load the YOLO model.

        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            from ultralytics import YOLO

            if os.path.exists(self.model_path):
                print(f"[YOLO] Loading custom model: {self.model_path}")
                self.model = YOLO(self.model_path)
            else:
                print(f"[YOLO] Custom model not found at {self.model_path}")
                print("[YOLO] Loading pretrained YOLOv8n for general detection...")
                self.model = YOLO("yolov8n.pt")
                self._is_pretrained = True

            self._class_names = self.model.names if self.model else {}
            self._loaded = True
            print(f"[YOLO] Model loaded. Classes: {list(self._class_names.values())}")
            return True

        except ImportError:
            print("[YOLO] Ultralytics not installed. YOLO detection disabled.")
            return False
        except Exception as e:
            print(f"[YOLO] Failed to load model: {e}")
            return False

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run YOLO inference on a frame.

        Args:
            frame: BGR image from OpenCV

        Returns:
            List of Detection objects
        """
        if not self._loaded or self.model is None:
            return []

        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                # Bounding box in xyxy format
                x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
                confidence = float(boxes.conf[i].cpu().numpy())
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = self._class_names.get(class_id, f"class_{class_id}")

                # Skip excluded classes (e.g., "person")
                if class_name in self.EXCLUDED_CLASSES:
                    continue

                detection = Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    center=((x1 + x2) // 2, (y1 + y2) // 2)
                )
                detections.append(detection)

        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """Draw detection bounding boxes and labels on the frame."""
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            label = f"{det.class_name} {det.confidence:.2f}"

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label background
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(
                frame,
                (x1, y1 - text_size[1] - 10),
                (x1 + text_size[0] + 10, y1),
                color, -1
            )
            cv2.putText(
                frame, label, (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )

        return frame

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def class_names(self) -> dict:
        return self._class_names

    def release(self):
        """Release model resources."""
        self.model = None
        self._loaded = False
