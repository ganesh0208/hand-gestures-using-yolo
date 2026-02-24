"""Find DroidCam virtual webcam device index."""
import cv2

print("Scanning for cameras (including DroidCam virtual webcam)...\n")

# The DroidCam PC client creates a virtual webcam.
# We need to find which device index it's on.
# Try both DSHOW and MSMF backends.

for backend_name, backend in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]:
    print(f"--- Backend: {backend_name} ---")
    for i in range(10):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            ret, frame = cap.read()
            has_frame = ret and frame is not None and frame.size > 0
            cap.release()
            print(f"  Device {i}: OPEN  {w}x{h}  frames={'YES' if has_frame else 'NO'}")
        else:
            pass  # Don't print closed devices to keep output clean
    print()
