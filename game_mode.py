"""
Game Mode — Gesture-Controlled Gaming Launcher

A SEPARATE launcher for gaming (does NOT replace main.py).
Optimized for low-latency continuous key holding.

Usage:
    python game_mode.py                          # Default: Hill Climb Racing
    python game_mode.py --profile general_racing # Use a different profile
    python game_mode.py --no-directinput         # For browser games
    python game_mode.py --delay 5                # 5s delay before starting

Controls (keyboard, while game window is focused):
    Q     — Quit game mode
    D     — Toggle debug overlay
    P     — Pause/Resume gesture input
"""

import cv2
import sys
import os
import time
import argparse
import numpy as np
import yaml
from colorama import init, Fore, Style

init()

from core.hand_tracker import HandTracker
from core.gesture_recognizer import GestureRecognizer
from core.gesture_smoother import GestureSmoother
from actions.game_controller import GameController
from core.camera import FPSCounter


def load_game_profiles() -> dict:
    """Load game profiles from YAML."""
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "config", "game_profiles.yaml"
    )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def draw_game_hud(
    frame: np.ndarray,
    fps: float,
    gesture: str,
    raw_gesture: str,
    held_keys: set,
    profile_gestures: dict,
    paused: bool,
    stable_frames: int,
    overlay_color: tuple = (0, 200, 255),
) -> np.ndarray:
    """
    Draw a gaming-optimized HUD overlay on the frame.
    Shows current gesture, active keys, and control mapping.
    """
    h, w = frame.shape[:2]

    # === Top bar: status ===
    cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.rectangle(frame, (0, 0), (w, 50), tuple(overlay_color), 2)

    # FPS
    fps_color = (0, 255, 0) if fps >= 20 else (0, 165, 255) if fps >= 15 else (0, 0, 255)
    cv2.putText(frame, f"FPS: {fps:.0f}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, fps_color, 2)

    # Mode label
    status = "PAUSED" if paused else "GAMING"
    status_color = (0, 0, 255) if paused else (0, 255, 0)
    cv2.putText(frame, f"[{status}]", (w // 2 - 60, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    # Stability indicator
    stability_bar_w = min(stable_frames * 8, 100)
    cv2.rectangle(frame, (w - 120, 15), (w - 120 + stability_bar_w, 35),
                  (0, 255, 0), -1)
    cv2.rectangle(frame, (w - 120, 15), (w - 20, 35), (100, 100, 100), 1)

    # === Current Gesture (large, center) ===
    if gesture != "none":
        # Find label from profile
        gesture_cfg = profile_gestures.get(gesture, {})
        label = gesture_cfg.get("label", gesture.upper())
        key = gesture_cfg.get("key", "?")
        gtype = gesture_cfg.get("type", "?")

        # Large gesture label
        text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = h // 2 - 30

        # Background box
        cv2.rectangle(frame,
                      (text_x - 15, text_y - text_size[1] - 15),
                      (text_x + text_size[0] + 15, text_y + 20),
                      (0, 0, 0), -1)
        cv2.rectangle(frame,
                      (text_x - 15, text_y - text_size[1] - 15),
                      (text_x + text_size[0] + 15, text_y + 20),
                      tuple(overlay_color), 2)

        cv2.putText(frame, label, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, tuple(overlay_color), 3)

        # Key info below
        key_text = f"Key: {key.upper()} ({gtype})"
        kt_size = cv2.getTextSize(key_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.putText(frame, key_text, ((w - kt_size[0]) // 2, text_y + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # === Bottom bar: Held Keys ===
    cv2.rectangle(frame, (0, h - 60), (w, h), (20, 20, 20), -1)
    cv2.rectangle(frame, (0, h - 60), (w, h), tuple(overlay_color), 2)

    if held_keys:
        keys_text = "HOLDING: " + " + ".join(k.upper() for k in held_keys)
        cv2.putText(frame, keys_text, (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "NO KEYS HELD", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)

    # Raw vs smoothed (debug)
    if raw_gesture != gesture:
        cv2.putText(frame, f"Raw: {raw_gesture}", (w - 200, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

    # === Side panel: Control mappings ===
    panel_x = w - 220
    panel_y = 70
    cv2.rectangle(frame, (panel_x - 10, panel_y - 10),
                  (w - 5, panel_y + len(profile_gestures) * 30 + 10),
                  (20, 20, 20), -1)
    cv2.rectangle(frame, (panel_x - 10, panel_y - 10),
                  (w - 5, panel_y + len(profile_gestures) * 30 + 10),
                  (60, 60, 60), 1)

    cv2.putText(frame, "CONTROLS", (panel_x, panel_y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, tuple(overlay_color), 1)

    for i, (gname, gcfg) in enumerate(profile_gestures.items()):
        y = panel_y + 35 + i * 28
        is_active = gname == gesture
        color = (0, 255, 0) if is_active else (150, 150, 150)
        marker = ">>>" if is_active else "   "
        text = f"{marker} {gname:12s} -> {gcfg['key'].upper()}"
        cv2.putText(frame, text, (panel_x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Gesture-Controlled Gaming Mode")
    parser.add_argument("--profile", default="hill_climb_racing",
                        help="Game profile name from game_profiles.yaml")
    parser.add_argument("--camera", type=int, default=None, help="Camera device ID")
    parser.add_argument("--droidcam-ip", type=str, default=None,
                        help="DroidCam phone IP (e.g. 192.168.1.100)")
    parser.add_argument("--no-directinput", action="store_true",
                        help="Use pynput instead of DirectInput (for browser games)")
    parser.add_argument("--delay", type=int, default=3,
                        help="Seconds to wait before activating controls")
    parser.add_argument("--debug", action="store_true", help="Show hand landmarks")
    parser.add_argument("--test", action="store_true",
                        help="Test key sending (open Notepad first!)")
    args = parser.parse_args()

    # Print banner
    print(f"""
{Fore.YELLOW}╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   {Fore.WHITE}🎮  GESTURE-CONTROLLED GAMING MODE{Fore.YELLOW}                          ║
║                                                              ║
║   {Fore.GREEN}Play games using hand gestures!{Fore.YELLOW}                             ║
║   {Fore.CYAN}Controls: Q=Quit  D=Debug  P=Pause  T=Test keys{Fore.YELLOW}             ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
""")

    # Load game profiles
    all_profiles = load_game_profiles()
    game_settings = all_profiles.get("game_settings", {})

    profile_name = args.profile
    profiles = all_profiles.get("profiles", {})

    if profile_name not in profiles:
        print(f"{Fore.RED}[ERROR] Profile '{profile_name}' not found!{Style.RESET_ALL}")
        print(f"Available profiles: {', '.join(profiles.keys())}")
        sys.exit(1)

    profile = profiles[profile_name]
    print(f"{Fore.GREEN}[GAME] Loaded profile: {profile['label']}{Style.RESET_ALL}")
    print(f"{Fore.CYAN}[GAME] {profile['description']}{Style.RESET_ALL}\n")

    # === Initialize Components ===
    cam_w = game_settings.get("camera_width", 640)
    cam_h = game_settings.get("camera_height", 480)

    # Camera — Smart loader with DroidCam support & auto-fallback
    print(f"{Fore.YELLOW}[INIT] Opening camera...{Style.RESET_ALL}")

    # Load main settings for camera_loader (it reads droidcam config from here)
    from config import load_settings
    main_settings = load_settings()

    from core.camera_loader import load_camera
    cap, camera_source = load_camera(
        main_settings,
        camera_override=args.camera,
        droidcam_ip=args.droidcam_ip,
        width=cam_w,
        height=cam_h,
        fps=game_settings.get("camera_fps", 30),
    )
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"{Fore.GREEN}[CAMERA] Source: {camera_source} — {actual_w}x{actual_h}{Style.RESET_ALL}")

    # Hand Tracker (MediaPipe only — no YOLO for speed)
    print(f"{Fore.YELLOW}[INIT] Loading hand tracker...{Style.RESET_ALL}")
    hand_tracker = HandTracker(
        max_hands=1,  # Single hand for gaming
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    # Gesture Recognizer
    gesture_recognizer = GestureRecognizer(
        swipe_threshold=80,
        pinch_threshold=40,
    )

    # Gaming-optimized Gesture Smoother
    smoother = GestureSmoother(
        window_size=game_settings.get("smoothing_window", 5),
        threshold=game_settings.get("smoothing_threshold", 0.6),
        hysteresis_bonus=game_settings.get("hysteresis_bonus", 0.15),
        min_confidence=game_settings.get("min_confidence", 0.70),
        release_delay_ms=game_settings.get("release_delay_ms", 150),
    )

    # Game Controller (key holding)
    use_directinput = not args.no_directinput
    game_controller = GameController(use_directinput=use_directinput)
    game_controller.load_profile(profile)
    input_method = "DirectInput (SendInput)" if use_directinput else "pynput"
    print(f"{Fore.CYAN}[GAME] Input method: {input_method}{Style.RESET_ALL}")

    # === Test mode: verify keys work ===
    if args.test:
        print(f"\n{Fore.YELLOW}[TEST] Testing key output in 3 seconds...{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}[TEST] Open Notepad or your game and click on it!{Style.RESET_ALL}")
        time.sleep(3)
        game_controller.test_keys()
        print(f"{Fore.GREEN}[TEST] Done! Did you see the key presses?{Style.RESET_ALL}")
        cap.release()
        return

    # FPS counter
    fps_counter = FPSCounter(window_size=30)

    # State
    show_debug = args.debug
    paused = True  # Start paused for countdown
    overlay_color = tuple(profile.get("overlay_color", [0, 200, 255]))

    # === Countdown before starting ===
    delay = args.delay
    print(f"\n{Fore.YELLOW}[GAME] Starting in {delay} seconds — switch to your game!{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}[GAME] Keep the camera window visible (or use Alt+Tab).{Style.RESET_ALL}\n")

    countdown_start = time.time()
    while time.time() - countdown_start < delay:
        ret, frame = cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            remaining = delay - int(time.time() - countdown_start)

            # Draw countdown
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)
            text = f"Starting in {remaining}..."
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)[0]
            tx = (frame.shape[1] - text_size[0]) // 2
            ty = (frame.shape[0] + text_size[1]) // 2
            cv2.putText(frame, text, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 255), 4)

            sub = "Switch to your game now!"
            sub_size = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
            cv2.putText(frame, sub, ((frame.shape[1] - sub_size[0]) // 2, ty + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow("Game Mode", frame)
            cv2.waitKey(1)

    # Make camera window always-on-top so it doesn't steal game focus
    try:
        import ctypes
        hwnd = ctypes.windll.user32.FindWindowW(None, "Game Mode")
        if hwnd:
            # HWND_TOPMOST = -1, SWP_NOMOVE|SWP_NOSIZE = 0x0001|0x0003
            ctypes.windll.user32.SetWindowPos(
                hwnd, -1, 0, 0, 0, 0, 0x0001 | 0x0002
            )
            print(f"{Fore.CYAN}[GAME] Camera window set to always-on-top{Style.RESET_ALL}")
    except Exception as e:
        print(f"[WARN] Could not set always-on-top: {e}")

    paused = False
    print(f"{Fore.GREEN}[GAME] 🎮 ACTIVE — gesture controls are now live!{Style.RESET_ALL}")
    print(f"{Fore.CYAN}[GAME] TIP: Click on your GAME window to give it focus!{Style.RESET_ALL}\n")

    # === Main Game Loop ===
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.005)
                continue

            frame = cv2.flip(frame, 1)
            fps = fps_counter.tick()
            fh, fw = frame.shape[:2]
            gesture_recognizer.set_frame_shape(fh, fw)

            current_gesture = "none"
            raw_gesture = "none"
            confidence = 0.0
            stable_frames = 0

            # === Hand Detection ===
            hands = hand_tracker.process(frame)

            if hands:
                hand_data = hands[0]  # Use first hand only for gaming

                # Draw landmarks if debug mode
                if show_debug:
                    hand_tracker.draw_landmarks(
                        frame, hand_data,
                        draw_connections=True,
                        draw_bbox=True,
                        draw_finger_state=True
                    )

                # Recognize gesture
                result = gesture_recognizer.recognize(hand_data)
                raw_gesture = result.gesture_name
                confidence = result.confidence

                # Smooth gesture
                smoothed = smoother.update(raw_gesture, confidence)
                current_gesture = smoothed.gesture
                stable_frames = smoothed.stable_frames

                # Update game controller (sends key events)
                if not paused:
                    game_controller.update(current_gesture, smoothed.changed)
                    if smoothed.changed and current_gesture != "none":
                        gesture_cfg = profile.get("gestures", {}).get(current_gesture, {})
                        label = gesture_cfg.get("label", current_gesture)
                        print(f"{Fore.GREEN}  🎮 {label}{Style.RESET_ALL}")

            else:
                # No hand detected — release all keys
                smoothed = smoother.update("none", 0.0)
                if not paused and smoothed.changed:
                    game_controller.update("none", True)

            # === Draw Game HUD ===
            frame = draw_game_hud(
                frame,
                fps=fps,
                gesture=current_gesture,
                raw_gesture=raw_gesture,
                held_keys=game_controller.held_keys,
                profile_gestures=profile.get("gestures", {}),
                paused=paused,
                stable_frames=stable_frames,
                overlay_color=overlay_color,
            )

            cv2.imshow("Game Mode", frame)

            # === Key Input ===
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print(f"\n{Fore.YELLOW}[GAME] Quitting...{Style.RESET_ALL}")
                break
            elif key == ord('d'):
                show_debug = not show_debug
                print(f"{Fore.CYAN}  [DEBUG] {'ON' if show_debug else 'OFF'}{Style.RESET_ALL}")
            elif key == ord('p'):
                paused = not paused
                if paused:
                    game_controller.release_all()
                state = "PAUSED" if paused else "ACTIVE"
                print(f"{Fore.CYAN}  [GAME] {state}{Style.RESET_ALL}")
            elif key == ord('t'):
                # Test keys — pause, test, resume
                game_controller.release_all()
                print(f"{Fore.YELLOW}  [TEST] Testing keys in 2s — click on your game!{Style.RESET_ALL}")
                time.sleep(2)
                game_controller.test_keys()
                print(f"{Fore.GREEN}  [TEST] Done!{Style.RESET_ALL}")

    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}[GAME] Interrupted.{Style.RESET_ALL}")

    finally:
        game_controller.cleanup()
        cap.release()
        hand_tracker.release()
        cv2.destroyAllWindows()
        print(f"{Fore.GREEN}[GAME] Cleanup complete. GG! 🎮{Style.RESET_ALL}")


if __name__ == "__main__":
    main()
