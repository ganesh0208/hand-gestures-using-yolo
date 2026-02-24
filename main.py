"""
Main Entry Point — Gesture-Based Screen Control System

Runs the complete pipeline:
    Webcam → MediaPipe → Gesture Recognition → Action Execution

Controls:
    Q     — Quit
    M     — Cycle through modes (default → presentation → media → browsing)
    SPACE — Toggle gesture control on/off
    D     — Toggle debug visualizations
    Y     — Toggle YOLO detection on/off
"""

import cv2
import sys
import time
import argparse
import numpy as np
from colorama import init, Fore, Style

# Initialize colorama for Windows
init()

from core.hand_tracker import HandTracker
from core.gesture_recognizer import GestureRecognizer
from core.gesture_state import GestureStateMachine
from core.action_controller import ActionController
from core.utils import draw_info_panel, draw_gesture_indicator
from core.camera import FPSCounter
from config import load_settings


# Available modes
MODES = ["default", "presentation", "media", "browsing"]


def print_banner():
    """Print a startup banner."""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   {Fore.WHITE}🖐️  GESTURE-BASED SCREEN CONTROL SYSTEM{Fore.CYAN}                     ║
║                                                              ║
║   {Fore.GREEN}Real-time hand gesture recognition for screen control{Fore.CYAN}       ║
║   {Fore.YELLOW}Using MediaPipe + YOLOv8 + PyAutoGUI{Fore.CYAN}                        ║
║                                                              ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║   {Fore.WHITE}Controls:{Fore.CYAN}                                                   ║
║     Q     — Quit                                             ║
║     M     — Change mode                                      ║
║     SPACE — Toggle gesture control                           ║
║     D     — Toggle debug view                                ║
║     Y     — Toggle YOLO detection                            ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""
    print(banner)


def main():
    parser = argparse.ArgumentParser(description="Gesture-Based Screen Control System")
    parser.add_argument("--camera", type=int, default=None, help="Camera device ID")
    parser.add_argument("--droidcam-ip", type=str, default=None,
                        help="DroidCam phone IP (e.g. 192.168.1.100)")
    parser.add_argument("--mode", default="default", choices=MODES, help="Initial mode")
    parser.add_argument("--no-yolo", action="store_true", help="Disable YOLO detection")
    parser.add_argument("--no-actions", action="store_true", help="Disable action execution")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    print_banner()

    # Load settings
    settings = load_settings()

    # === Initialize Components ===
    print(f"{Fore.YELLOW}[INIT] Initializing components...{Style.RESET_ALL}")

    # Camera — Smart loader with DroidCam support & auto-fallback
    from core.camera_loader import load_camera
    cap, camera_source = load_camera(
        settings,
        camera_override=args.camera,
        droidcam_ip=args.droidcam_ip,
    )
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{Fore.GREEN}[CAMERA] Source: {camera_source} — {actual_w}x{actual_h}{Style.RESET_ALL}")

    flip_horizontal = settings["camera"]["flip_horizontal"]

    # Hand Tracker
    mp_settings = settings["mediapipe"]
    hand_tracker = HandTracker(
        max_hands=mp_settings["max_hands"],
        min_detection_confidence=mp_settings["min_detection_confidence"],
        min_tracking_confidence=mp_settings["min_tracking_confidence"],
        model_complexity=mp_settings["model_complexity"]
    )

    # Gesture Recognizer
    gesture_settings = settings["gesture"]
    gesture_recognizer = GestureRecognizer(
        swipe_threshold=gesture_settings["swipe_threshold"],
        pinch_threshold=gesture_settings["pinch_threshold"]
    )

    # Gesture State Machine
    state_machine = GestureStateMachine(
        debounce_frames=gesture_settings["debounce_frames"],
        cooldown_ms=gesture_settings["cooldown_ms"]
    )

    # Action Controller
    action_controller = ActionController(mode=args.mode)
    if args.no_actions:
        action_controller.set_enabled(False)

    # YOLO Detector (optional)
    yolo_detector = None
    use_yolo = settings["detection"]["use_yolo"] and not args.no_yolo

    if use_yolo:
        try:
            from models.yolo.gesture_detector import GestureDetector
            yolo_detector = GestureDetector(
                model_path=settings["detection"]["yolo_model_path"],
                confidence_threshold=settings["detection"]["yolo_confidence"],
                iou_threshold=settings["detection"]["yolo_iou_threshold"]
            )
            if not yolo_detector.load():
                print(f"{Fore.RED}[WARN] YOLO failed to load. Continuing with MediaPipe only.{Style.RESET_ALL}")
                yolo_detector = None
                use_yolo = False
        except Exception as e:
            print(f"{Fore.RED}[WARN] YOLO not available: {e}{Style.RESET_ALL}")
            yolo_detector = None
            use_yolo = False

    # FPS Counter
    fps_counter = FPSCounter(window_size=30)

    # State variables
    current_mode_idx = MODES.index(args.mode)
    show_debug = args.debug or settings["display"]["show_landmarks"]
    show_yolo = use_yolo
    last_action_text = ""
    action_text_time = 0.0

    window_name = settings["display"]["window_name"]
    print(f"{Fore.GREEN}[READY] System is running! Show your hand gestures.{Style.RESET_ALL}\n")

    try:
        while True:
            # Read frame directly from OpenCV
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            # Flip for mirror mode
            if flip_horizontal:
                frame = cv2.flip(frame, 1)

            # Update FPS
            fps = fps_counter.tick()
            h, w = frame.shape[:2]

            # Update frame shape for gesture recognizer
            gesture_recognizer.set_frame_shape(h, w)

            current_gesture = "none"
            gesture_confidence = 0.0

            # === YOLO Detection ===
            yolo_detections = []
            if show_yolo and yolo_detector:
                yolo_detections = yolo_detector.detect(frame)
                if show_debug:
                    yolo_detector.draw_detections(frame, yolo_detections)

            # === MediaPipe Hand Tracking ===
            hands = hand_tracker.process(frame)

            for hand_data in hands:
                # Draw landmarks (always show when hands detected for feedback)
                if show_debug:
                    hand_tracker.draw_landmarks(
                        frame, hand_data,
                        draw_connections=True,
                        draw_bbox=True,
                        draw_finger_state=True
                    )

                # Recognize gesture
                gesture_result = gesture_recognizer.recognize(hand_data)
                current_gesture = gesture_result.gesture_name
                gesture_confidence = gesture_result.confidence

                # Print detected gesture for feedback
                if current_gesture not in ("none", "unknown"):
                    print(f"  🔍 Detected: {current_gesture} (conf: {gesture_confidence:.2f}, fingers: {hand_data.fingers_up})", end="\r")

                # Update state machine
                triggered = state_machine.update(gesture_result)

                if triggered:
                    print(f"\n{Fore.YELLOW}  ⚡ TRIGGERED: {triggered}{Style.RESET_ALL}")
                    # Execute action
                    action_desc = action_controller.execute(
                        gesture_name=triggered,
                        hand_data=hand_data,
                        frame_shape=(h, w)
                    )
                    if action_desc:
                        last_action_text = action_desc
                        action_text_time = time.time()
                        print(f"{Fore.GREEN}  ▶ {action_desc}{Style.RESET_ALL}")
                    else:
                        print(f"{Fore.RED}  ✗ No action executed for: {triggered}{Style.RESET_ALL}")

                # For "point" gesture, continuously move cursor (no debounce needed)
                if (
                    current_gesture == "point"
                    and state_machine.system_active
                    and action_controller.is_enabled
                ):
                    action_controller.execute(
                        gesture_name="point",
                        hand_data=hand_data,
                        frame_shape=(h, w)
                    )

                # Draw gesture indicator above hand
                if current_gesture != "unknown" and current_gesture != "none":
                    draw_gesture_indicator(
                        frame, current_gesture,
                        hand_data.bbox
                    )

            # Clear action text after 2 seconds
            if time.time() - action_text_time > 2.0:
                last_action_text = ""

            # Draw info panel (HUD)
            frame = draw_info_panel(
                frame,
                fps=fps,
                gesture=current_gesture,
                confidence=gesture_confidence,
                mode=action_controller.current_mode,
                system_active=state_machine.system_active,
                action_text=last_action_text
            )

            # Show frame
            cv2.imshow(window_name, frame)

            # === Handle Key Input ===
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print(f"\n{Fore.YELLOW}[EXIT] Shutting down...{Style.RESET_ALL}")
                break

            elif key == ord('m'):
                # Cycle modes
                current_mode_idx = (current_mode_idx + 1) % len(MODES)
                mode = MODES[current_mode_idx]
                action_controller.set_mode(mode)
                print(f"{Fore.CYAN}  [MODE] Switched to: {mode}{Style.RESET_ALL}")

            elif key == ord(' '):
                # Toggle control
                state_machine.system_active = not state_machine.system_active
                state = "ACTIVE" if state_machine.system_active else "PAUSED"
                print(f"{Fore.CYAN}  [SYSTEM] {state}{Style.RESET_ALL}")

            elif key == ord('d'):
                show_debug = not show_debug
                print(f"{Fore.CYAN}  [DEBUG] {'ON' if show_debug else 'OFF'}{Style.RESET_ALL}")

            elif key == ord('y'):
                if yolo_detector:
                    show_yolo = not show_yolo
                    print(f"{Fore.CYAN}  [YOLO] {'ON' if show_yolo else 'OFF'}{Style.RESET_ALL}")

    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}[EXIT] Interrupted by user.{Style.RESET_ALL}")

    finally:
        # Cleanup
        cap.release()
        hand_tracker.release()
        if yolo_detector:
            yolo_detector.release()
        cv2.destroyAllWindows()
        print(f"{Fore.GREEN}[EXIT] Cleanup complete. Goodbye! 👋{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
