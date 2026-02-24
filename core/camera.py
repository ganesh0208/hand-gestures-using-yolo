"""
Camera Module — Threaded webcam capture for low-latency video processing.

Uses a separate thread for frame reading so the main processing loop
is never blocked waiting for the next frame from the camera.
"""

import cv2
import threading
import time
from typing import Optional, Tuple


class Camera:
    """Threaded webcam capture with configurable resolution and FPS."""

    def __init__(
        self,
        device_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        flip_horizontal: bool = True
    ):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.target_fps = fps
        self.flip_horizontal = flip_horizontal

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame = None
        self._frame_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Performance metrics
        self._frame_count = 0
        self._start_time = 0.0
        self._fps = 0.0

    def start(self) -> bool:
        """Initialize the camera and start the capture thread."""
        self._cap = cv2.VideoCapture(self.device_id, cv2.CAP_DSHOW)

        if not self._cap.isOpened():
            print(f"[ERROR] Cannot open camera device {self.device_id}")
            return False

        # Configure camera properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency

        # Read actual dimensions (camera may not support requested)
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CAMERA] Opened device {self.device_id} at {actual_w}x{actual_h}")

        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

        return True

    def _capture_loop(self):
        """Continuously capture frames in a background thread."""
        while self._running:
            ret, frame = self._cap.read()
            if not ret:
                continue

            if self.flip_horizontal:
                frame = cv2.flip(frame, 1)

            with self._frame_lock:
                self._frame = frame
                self._frame_count += 1

    def read(self) -> Tuple[bool, Optional[any]]:
        """Read the latest frame. Returns (success, frame)."""
        with self._frame_lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    @property
    def fps(self) -> float:
        """Calculate actual capture FPS."""
        elapsed = time.time() - self._start_time
        if elapsed > 0:
            self._fps = self._frame_count / elapsed
        return round(self._fps, 1)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def frame_size(self) -> Tuple[int, int]:
        """Return (width, height) of the capture frames."""
        if self._cap and self._cap.isOpened():
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            return w, h
        return self.width, self.height

    def stop(self):
        """Stop the capture thread and release the camera."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
        print("[CAMERA] Released camera device")

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


class FPSCounter:
    """Real-time FPS counter using a sliding window approach."""

    def __init__(self, window_size: int = 30):
        self._window_size = window_size
        self._timestamps = []

    def tick(self) -> float:
        """Record a frame tick and return current FPS."""
        now = time.time()
        self._timestamps.append(now)

        # Keep only recent timestamps
        while len(self._timestamps) > self._window_size:
            self._timestamps.pop(0)

        if len(self._timestamps) < 2:
            return 0.0

        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed > 0:
            return round((len(self._timestamps) - 1) / elapsed, 1)
        return 0.0
