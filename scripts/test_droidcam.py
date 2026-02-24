"""Test DroidCam stream URLs to find the correct one."""
import urllib.request
import cv2

IP = "172.16.98.110"
PORT = 4747
BASE = f"http://{IP}:{PORT}"

# Known DroidCam URL patterns
urls = [
    "/video",
    "/mjpegfeed",
    "/videofeed",
    "/mjpegfeed?640x480",
    "/video?640x480",
    "/shot.jpg",
]

print(f"Testing DroidCam at {BASE}\n")

# Step 1: Check HTTP content types
for path in urls:
    url = BASE + path
    try:
        r = urllib.request.urlopen(url, timeout=2)
        ct = r.headers.get("Content-Type", "unknown")
        print(f"  {path:25s} -> HTTP {r.status}  Content-Type: {ct}")
        r.close()
    except Exception as e:
        print(f"  {path:25s} -> FAILED ({e})")

# Step 2: Try cv2.VideoCapture with each URL
print("\nTesting OpenCV stream capture:")
for path in urls:
    url = BASE + path
    try:
        cap = cv2.VideoCapture(url)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"  {path:25s} -> WORKS! Frame: {w}x{h}")
            else:
                print(f"  {path:25s} -> Opened but no frames")
            cap.release()
        else:
            print(f"  {path:25s} -> Cannot open")
    except Exception as e:
        print(f"  {path:25s} -> ERROR: {e}")
