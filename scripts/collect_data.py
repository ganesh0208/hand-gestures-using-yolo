"""
Data Collection Script — Capture gesture images from webcam.

Captures images of specific hand gestures and saves them organized
by class for YOLO training.

Usage:
    python scripts/collect_data.py --gesture open_palm --count 200
"""

import os
import cv2
import time
import argparse
from datetime import datetime


GESTURE_CLASSES = [
    "open_palm", "fist", "point", "thumbs_up", "thumbs_down",
    "peace", "ok_sign", "three_fingers"
]


def collect_data(
    gesture: str,
    count: int = 200,
    output_dir: str = "data/gestures",
    camera_id: int = 0,
    delay_ms: int = 100
):
    """
    Capture gesture images from the webcam.

    Args:
        gesture: Gesture class name
        count: Number of images to capture
        output_dir: Base directory for saving images
        camera_id: Webcam device index
        delay_ms: Delay between captures in milliseconds
    """
    save_dir = os.path.join(output_dir, gesture)
    os.makedirs(save_dir, exist_ok=True)

    # Count existing images
    existing = len([f for f in os.listdir(save_dir) if f.endswith('.jpg')])
    print(f"\n{'='*50}")
    print(f"  Gesture Data Collection")
    print(f"  Class: {gesture}")
    print(f"  Target: {count} images")
    print(f"  Existing: {existing} images")
    print(f"  Saving to: {save_dir}")
    print(f"{'='*50}")

    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[ERROR] Cannot open camera!")
        return

    print("\nControls:")
    print("  SPACE - Start/Stop capture")
    print("  Q     - Quit")
    print("\nShow your hand gesture and press SPACE to start capturing...\n")

    capturing = False
    captured = 0

    while captured < count:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # Mirror

        # Draw UI
        h, w = frame.shape[:2]

        # Status bar
        status = "CAPTURING" if capturing else "READY (press SPACE)"
        color = (0, 0, 255) if capturing else (0, 255, 0)
        cv2.rectangle(frame, (0, 0), (w, 60), (30, 30, 30), -1)
        cv2.putText(frame, f"Gesture: {gesture}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Captured: {captured}/{count}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, status, (w - 350, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Progress bar
        progress = captured / count
        bar_w = int(w * progress)
        cv2.rectangle(frame, (0, 60), (bar_w, 65), (0, 255, 0), -1)

        # Guide box (center region to place hand)
        cx, cy = w // 2, h // 2
        box_size = 250
        cv2.rectangle(
            frame,
            (cx - box_size, cy - box_size),
            (cx + box_size, cy + box_size),
            (255, 255, 0), 2
        )
        cv2.putText(frame, "Place hand here", (cx - 100, cy - box_size - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            capturing = not capturing

        if capturing:
            # Save the frame (crop to guide box region)
            crop = frame[cy - box_size:cy + box_size, cx - box_size:cx + box_size]

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{gesture}_{existing + captured:04d}_{timestamp}.jpg"
            filepath = os.path.join(save_dir, filename)

            cv2.imwrite(filepath, crop)
            captured += 1

            # Show capture flash effect
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, h), (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            cv2.imshow("Data Collection", frame)
            cv2.waitKey(delay_ms)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] Captured {captured} images for '{gesture}'")
    print(f"[DONE] Total in {save_dir}: {existing + captured} images")


def main():
    parser = argparse.ArgumentParser(description="Collect gesture training data")
    parser.add_argument(
        "--gesture", required=True, choices=GESTURE_CLASSES,
        help="Gesture class to collect"
    )
    parser.add_argument("--count", type=int, default=200, help="Number of images")
    parser.add_argument("--output-dir", default="data/gestures", help="Output directory")
    parser.add_argument("--camera", type=int, default=0, help="Camera device ID")
    parser.add_argument("--delay", type=int, default=100, help="Delay between captures (ms)")
    args = parser.parse_args()

    collect_data(
        gesture=args.gesture,
        count=args.count,
        output_dir=args.output_dir,
        camera_id=args.camera,
        delay_ms=args.delay
    )


if __name__ == "__main__":
    main()
