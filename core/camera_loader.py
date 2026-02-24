"""
Camera Loader — Smart camera initialization with DroidCam support.

Provides automatic detection and connection to DroidCam (mobile camera)
with fallback to the default laptop webcam. Returns a standard
cv2.VideoCapture object so the rest of the pipeline works without
any modifications.

Connection Priority:
    1. DroidCam IP stream (http://PHONE_IP:PORT/video)
    2. DroidCam USB device (scans device indexes 0-5)
    3. Default laptop webcam (device_id from settings)

Usage:
    from core.camera_loader import load_camera

    cap, source_name = load_camera(settings)
    # cap is a regular cv2.VideoCapture — use it normally
"""

import cv2
import time
import urllib.request
import socket
from typing import Optional, Tuple
from colorama import Fore, Style


# ======================================================================
#  DroidCam defaults
# ======================================================================
DROIDCAM_DEFAULT_PORT = 4747
DROIDCAM_DEVICE_NAME = "DroidCam"
MAX_DEVICE_SCAN = 6            # Scan device indexes 0..5
IP_CONNECT_TIMEOUT_S = 3       # Seconds to wait for IP stream
FRAME_VERIFY_TIMEOUT_S = 2     # Seconds to wait for first frame


def _log(tag: str, msg: str, color: str = Fore.GREEN):
    """Print a coloured log line."""
    print(f"{color}[{tag}] {msg}{Style.RESET_ALL}")


# ------------------------------------------------------------------
#  IP stream helpers
# ------------------------------------------------------------------
def _probe_ip(ip: str, port: int = DROIDCAM_DEFAULT_PORT) -> bool:
    """Quick TCP probe to check if DroidCam is reachable on this IP:port."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(IP_CONNECT_TIMEOUT_S)
        result = sock.connect_ex((ip, port))
        sock.close()
        return result == 0
    except Exception:
        return False


def _try_ip_stream(
    ip: str,
    port: int = DROIDCAM_DEFAULT_PORT,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
) -> Optional[cv2.VideoCapture]:
    """
    Try to open DroidCam via its HTTP MJPEG stream.

    The DroidCam URL format is: http://<IP>:<PORT>/video
    An optional resolution parameter can be appended: ?<W>x<H>
    """
    url = f"http://{ip}:{port}/video"
    _log("DROIDCAM", f"Trying IP stream: {url}", Fore.YELLOW)

    # Quick TCP probe first (avoids long OpenCV timeout)
    if not _probe_ip(ip, port):
        _log("DROIDCAM", f"IP {ip}:{port} is not reachable", Fore.RED)
        return None

    try:
        cap = cv2.VideoCapture(url)
        if not cap.isOpened():
            _log("DROIDCAM", "cv2.VideoCapture could not open stream", Fore.RED)
            return None

        # Try to read one frame to confirm the stream is alive
        deadline = time.time() + FRAME_VERIFY_TIMEOUT_S
        while time.time() < deadline:
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                h, w = frame.shape[:2]
                _log("DROIDCAM", f"✓ IP stream connected — receiving {w}x{h}", Fore.GREEN)
                # Set desired resolution (DroidCam may or may not honour it)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            time.sleep(0.05)

        _log("DROIDCAM", "Stream opened but no frames received", Fore.RED)
        cap.release()
        return None

    except Exception as e:
        _log("DROIDCAM", f"IP stream error: {e}", Fore.RED)
        return None


# ------------------------------------------------------------------
#  Device-index scanning helpers
# ------------------------------------------------------------------
def _get_device_name(index: int) -> str:
    """
    Try to identify the device name for a given index.
    On Windows with DSHOW, the backend name property may be available.
    Falls back to 'Device <index>'.
    """
    try:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            backend = cap.getBackendName()
            cap.release()
            return f"Device {index} ({backend})"
        return f"Device {index}"
    except Exception:
        return f"Device {index}"


def _try_device_index(
    index: int,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    prefer_droidcam: bool = True,
    backend: int = None,
) -> Optional[Tuple[cv2.VideoCapture, str]]:
    """
    Try to open a camera device by index.
    Tries multiple backends (DSHOW, MSMF, auto) for maximum compatibility.
    DroidCam virtual webcam often only works with MSMF.

    Returns (cap, backend_name) or None.
    """
    backends = [(backend, "specified")] if backend is not None else [
        (cv2.CAP_DSHOW, "DSHOW"),
        (cv2.CAP_MSMF, "MSMF"),
    ]

    for cap_backend, bname in backends:
        try:
            cap = cv2.VideoCapture(index, cap_backend)
            if not cap.isOpened():
                continue

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Read a test frame to verify it works
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                _log("CAMERA", f"Device {index} opened at {actual_w}x{actual_h} ({bname})", Fore.GREEN)
                return cap, bname

            cap.release()
        except Exception:
            pass

    return None


def _scan_devices(
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    skip_index: Optional[int] = None,
) -> list:
    """
    Scan device indexes 0..<MAX_DEVICE_SCAN> with multiple backends
    and return a list of (index, cv2.VideoCapture, backend_name)
    for each working device.

    Does NOT release the captures — caller is responsible.
    """
    found = []
    found_indexes = set()  # Avoid duplicates across backends

    for idx in range(MAX_DEVICE_SCAN):
        if idx == skip_index or idx in found_indexes:
            continue
        result = _try_device_index(idx, width, height, fps)
        if result is not None:
            cap, bname = result
            found.append((idx, cap, bname))
            found_indexes.add(idx)
            _log("SCAN", f"  ✓ Device {idx} is available ({bname})", Fore.CYAN)
        else:
            _log("SCAN", f"  ✗ Device {idx} — not available", Fore.WHITE)
    return found


# ------------------------------------------------------------------
#  Main public API
# ------------------------------------------------------------------
def load_camera(
    settings: dict,
    camera_override: Optional[int] = None,
    droidcam_ip: Optional[str] = None,
    force_device_id: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[int] = None,
) -> Tuple[cv2.VideoCapture, str]:
    """
    Smart camera loader with DroidCam support and automatic fallback.

    Connection priority:
        1. DroidCam IP stream (if configured)
        2. Specific device index (if provided via --camera or settings)
        3. Auto-scan device indexes 0-5 and pick DroidCam or first available

    Args:
        settings:        Full settings dict (from config/settings.yaml)
        camera_override: CLI --camera value (overrides settings)
        droidcam_ip:     CLI --droidcam-ip value
        force_device_id: Bypass auto-detection, use this device index
        width:           Override capture width
        height:          Override capture height
        fps:             Override capture FPS

    Returns:
        (cv2.VideoCapture, source_description_string)

    Raises:
        SystemExit if no camera can be opened.
    """
    cam_cfg = settings.get("camera", {})
    droidcam_cfg = settings.get("droidcam", {})

    # Resolve final parameters
    w = width or cam_cfg.get("width", 1280)
    h = height or cam_cfg.get("height", 720)
    target_fps = fps or cam_cfg.get("fps", 30)

    dc_enabled = droidcam_cfg.get("enabled", False)
    dc_ip = droidcam_ip or droidcam_cfg.get("ip", "")
    dc_port = droidcam_cfg.get("port", DROIDCAM_DEFAULT_PORT)
    dc_prefer = droidcam_cfg.get("prefer_over_webcam", True)

    # ── Step 1: Try DroidCam IP stream ────────────────────────────
    if dc_enabled and dc_ip:
        _log("CAMERA", f"DroidCam is enabled — trying IP {dc_ip}:{dc_port}", Fore.YELLOW)
        cap = _try_ip_stream(dc_ip, dc_port, w, h, target_fps)
        if cap is not None:
            return cap, f"DroidCam IP ({dc_ip}:{dc_port})"

        _log("CAMERA", "DroidCam IP stream failed — falling back to device scan", Fore.YELLOW)

    # ── Step 2: Forced device index (--camera CLI or settings) ────
    if force_device_id is not None:
        _log("CAMERA", f"Using forced device ID {force_device_id}", Fore.YELLOW)
        result = _try_device_index(force_device_id, w, h, target_fps)
        if result is not None:
            cap, bname = result
            return cap, f"Device {force_device_id} ({bname}, forced)"
        _log("CAMERA", f"Forced device {force_device_id} failed!", Fore.RED)

    # ── Step 3: Specific device from settings or CLI ──────────────
    device_id = camera_override if camera_override is not None else cam_cfg.get("device_id", 0)

    # When DroidCam is not preferred (i.e. we want the webcam), try the
    # configured device first — this is the fast path.
    if not dc_prefer:
        _log("CAMERA", f"Trying configured webcam device {device_id}...", Fore.YELLOW)
        result = _try_device_index(device_id, w, h, target_fps)
        if result is not None:
            cap, bname = result
            return cap, f"Webcam (Device {device_id}, {bname})"

    # ── Step 4: Auto-scan all device indexes ──────────────────────
    _log("CAMERA", "Scanning for available cameras...", Fore.YELLOW)
    devices = _scan_devices(w, h, target_fps)

    if not devices:
        _log("CAMERA", "No cameras found!", Fore.RED)
        print(f"\n{Fore.RED}╔═══════════════════════════════════════════════╗")
        print(f"║  No camera detected!                          ║")
        print(f"║                                                ║")
        print(f"║  Make sure your webcam is connected and not    ║")
        print(f"║  being used by another application.            ║")
        print(f"╚═══════════════════════════════════════════════╝{Style.RESET_ALL}\n")
        import sys
        sys.exit(1)

    # If DroidCam is preferred and there are multiple devices,
    # pick the one that is NOT the default laptop webcam (index 0).
    # DroidCam typically gets a higher device index.
    if dc_prefer and len(devices) > 1:
        # Prefer the higher-indexed device (likely DroidCam)
        best_idx, best_cap, best_bname = devices[-1]
        # Release all other captures
        for idx, cap, bname in devices:
            if idx != best_idx:
                cap.release()
        _log("CAMERA", f"Selected device {best_idx} — DroidCam ({best_bname})", Fore.GREEN)
        return best_cap, f"DroidCam (Device {best_idx}, {best_bname})"

    # Otherwise pick the first available (lowest index = built-in webcam)
    best_idx, best_cap, best_bname = devices[0]
    for idx, cap, bname in devices:
        if idx != best_idx:
            cap.release()

    return best_cap, f"Webcam (Device {best_idx}, {best_bname})"


# ------------------------------------------------------------------
#  Convenience: standalone test
# ------------------------------------------------------------------
if __name__ == "__main__":
    """Quick test — run with: python -m core.camera_loader"""
    import sys
    import os

    # Add project root to path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import load_settings

    settings = load_settings()
    cap, source = load_camera(settings)
    print(f"\n  Camera source: {source}")
    print(f"  Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)

        # Show source label on frame
        cv2.putText(
            frame, f"Source: {source}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        cv2.imshow("Camera Loader Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
