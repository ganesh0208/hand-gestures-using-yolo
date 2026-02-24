"""Try to find DroidCam on the local network."""
import socket
import sys

# Get local IP to guess the subnet
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return None

local_ip = get_local_ip()
print(f"  Your PC's local IP: {local_ip}")

if local_ip:
    subnet = ".".join(local_ip.split(".")[:3])
    print(f"  Subnet: {subnet}.x")
    print(f"\n  Scanning for DroidCam (port 4747) on {subnet}.1-254...")
    print(f"  (This may take a moment)\n")
    
    found = []
    for i in range(1, 255):
        ip = f"{subnet}.{i}"
        if ip == local_ip:
            continue
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.15)
            result = sock.connect_ex((ip, 4747))
            sock.close()
            if result == 0:
                print(f"  >>> FOUND DroidCam at {ip}:4747 <<<")
                found.append(ip)
        except Exception:
            pass
    
    if not found:
        print("  No DroidCam found on the network.")
        print("  Make sure DroidCam app is open on your phone")
        print("  and both devices are on the same WiFi network.")
    else:
        print(f"\n  DroidCam IP(s): {', '.join(found)}")
else:
    print("  Could not determine local IP.")
