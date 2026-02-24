"""
Benchmark Script — Measure FPS, latency, and throughput of the gesture pipeline.

Usage:
    python scripts/benchmark.py --duration 30
"""

import cv2
import time
import argparse
import statistics
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.camera import Camera
from core.hand_tracker import HandTracker
from core.gesture_recognizer import GestureRecognizer
from config import load_settings


def run_benchmark(duration: int = 30, use_yolo: bool = False):
    """
    Run a performance benchmark of the gesture pipeline.

    Args:
        duration: Benchmark duration in seconds
        use_yolo: Whether to include YOLO inference in benchmark
    """
    settings = load_settings()

    print("\n" + "=" * 60)
    print("  GESTURE PIPELINE BENCHMARK")
    print("=" * 60)

    # Initialize components
    camera = Camera(
        device_id=settings["camera"]["device_id"],
        width=settings["camera"]["width"],
        height=settings["camera"]["height"]
    )

    hand_tracker = HandTracker(
        max_hands=settings["mediapipe"]["max_hands"],
        min_detection_confidence=settings["mediapipe"]["min_detection_confidence"],
        min_tracking_confidence=settings["mediapipe"]["min_tracking_confidence"]
    )

    gesture_recognizer = GestureRecognizer()

    yolo_detector = None
    if use_yolo:
        try:
            from models.yolo.gesture_detector import GestureDetector
            yolo_detector = GestureDetector(
                model_path=settings["detection"]["yolo_model_path"]
            )
            yolo_detector.load()
        except Exception as e:
            print(f"[WARN] YOLO not available: {e}")

    if not camera.start():
        print("[ERROR] Cannot open camera")
        return

    print(f"\n  Duration: {duration}s")
    print(f"  Resolution: {settings['camera']['width']}x{settings['camera']['height']}")
    print(f"  YOLO: {'ON' if yolo_detector else 'OFF'}")
    print(f"\n  Running benchmark...")

    # Metrics
    frame_times = []
    mediapipe_times = []
    yolo_times = []
    gesture_times = []
    total_frames = 0
    hands_detected = 0

    start_time = time.time()

    try:
        while time.time() - start_time < duration:
            frame_start = time.time()

            ret, frame = camera.read()
            if not ret:
                continue

            h, w = frame.shape[:2]
            gesture_recognizer.set_frame_shape(h, w)

            # MediaPipe
            mp_start = time.time()
            hands = hand_tracker.process(frame)
            mp_time = (time.time() - mp_start) * 1000
            mediapipe_times.append(mp_time)

            if hands:
                hands_detected += 1

            # YOLO (if enabled)
            if yolo_detector:
                yolo_start = time.time()
                detections = yolo_detector.detect(frame)
                yolo_time = (time.time() - yolo_start) * 1000
                yolo_times.append(yolo_time)

            # Gesture Recognition
            for hand in hands:
                gr_start = time.time()
                gesture_recognizer.recognize(hand)
                gr_time = (time.time() - gr_start) * 1000
                gesture_times.append(gr_time)

            frame_time = (time.time() - frame_start) * 1000
            frame_times.append(frame_time)
            total_frames += 1

            # Progress
            elapsed = time.time() - start_time
            progress = int((elapsed / duration) * 40)
            bar = "█" * progress + "░" * (40 - progress)
            sys.stdout.write(f"\r  [{bar}] {elapsed:.0f}/{duration}s")
            sys.stdout.flush()

    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        hand_tracker.release()

    # Calculate results
    total_time = time.time() - start_time
    fps = total_frames / total_time if total_time > 0 else 0

    print(f"\n\n{'=' * 60}")
    print("  RESULTS")
    print("=" * 60)

    print(f"\n  Total Frames:      {total_frames}")
    print(f"  Total Time:        {total_time:.1f}s")
    print(f"  Average FPS:       {fps:.1f}")
    print(f"  Hands Detected:    {hands_detected} frames ({hands_detected/total_frames*100:.0f}%)")

    if frame_times:
        print(f"\n  --- Frame Processing ---")
        print(f"  Mean:    {statistics.mean(frame_times):.1f} ms")
        print(f"  Median:  {statistics.median(frame_times):.1f} ms")
        print(f"  P95:     {sorted(frame_times)[int(len(frame_times)*0.95)]:.1f} ms")
        print(f"  P99:     {sorted(frame_times)[int(len(frame_times)*0.99)]:.1f} ms")
        print(f"  Min:     {min(frame_times):.1f} ms")
        print(f"  Max:     {max(frame_times):.1f} ms")

    if mediapipe_times:
        print(f"\n  --- MediaPipe Inference ---")
        print(f"  Mean:    {statistics.mean(mediapipe_times):.1f} ms")
        print(f"  Median:  {statistics.median(mediapipe_times):.1f} ms")

    if yolo_times:
        print(f"\n  --- YOLO Inference ---")
        print(f"  Mean:    {statistics.mean(yolo_times):.1f} ms")
        print(f"  Median:  {statistics.median(yolo_times):.1f} ms")

    if gesture_times:
        print(f"\n  --- Gesture Recognition ---")
        print(f"  Mean:    {statistics.mean(gesture_times):.2f} ms")
        print(f"  Median:  {statistics.median(gesture_times):.2f} ms")

    print(f"\n{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(description="Benchmark gesture pipeline")
    parser.add_argument("--duration", type=int, default=30, help="Duration in seconds")
    parser.add_argument("--yolo", action="store_true", help="Include YOLO in benchmark")
    args = parser.parse_args()

    run_benchmark(duration=args.duration, use_yolo=args.yolo)


if __name__ == "__main__":
    main()
