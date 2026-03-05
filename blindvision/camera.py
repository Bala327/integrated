import subprocess
import base64
import os
import time
import cv2
import numpy as np
from config import RTSP_URL, CAPTURE_PATH, STREAM_PID_FILE

_stream_proc = None

def start_stream():
    """Start persistent ffmpeg RTSP stream → writes frames to CAPTURE_PATH."""
    global _stream_proc
    stop_stream()

    _stream_proc = subprocess.Popen([
        "ffmpeg",
        "-rtsp_transport", "tcp",
        "-i", RTSP_URL,
        "-vf", "fps=2",
        "-q:v", "2",
        "-update", "1",
        "-y",
        CAPTURE_PATH
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    with open(STREAM_PID_FILE, "w") as f:
        f.write(str(_stream_proc.pid))

    print(f"[CAM] Stream started PID={_stream_proc.pid}")
    time.sleep(3)   # wait for ISP warm-up
    return _stream_proc

def stop_stream():
    global _stream_proc
    if _stream_proc:
        try:
            _stream_proc.kill()
        except:
            pass
        _stream_proc = None
    if os.path.exists(STREAM_PID_FILE):
        try:
            with open(STREAM_PID_FILE) as f:
                pid = int(f.read().strip())
            os.kill(pid, 9)
        except:
            pass
        try:
            os.remove(STREAM_PID_FILE)
        except:
            pass

def capture_frame_bgr():
    """Return latest frame as BGR numpy array (for OpenCV face detection)."""
    try:
        if not os.path.exists(STREAM_PID_FILE):
            start_stream()
        if not os.path.exists(CAPTURE_PATH):
            time.sleep(2)
        if not os.path.exists(CAPTURE_PATH):
            return None
        frame = cv2.imread(CAPTURE_PATH)
        return frame
    except Exception as e:
        print(f"[CAM ERROR] {e}")
        return None

def capture_jpeg_b64():
    """Return latest frame as base64 JPEG string (for Gemini API)."""
    try:
        if not os.path.exists(STREAM_PID_FILE):
            start_stream()
        if not os.path.exists(CAPTURE_PATH):
            time.sleep(2)
        if not os.path.exists(CAPTURE_PATH):
            return None
        with open(CAPTURE_PATH, "rb") as f:
            data = f.read()
        if len(data) < 5000:
            print(f"[CAM] Frame too small: {len(data)} bytes")
            return None
        return base64.b64encode(data).decode("utf-8")
    except Exception as e:
        print(f"[CAM ERROR] {e}")
        return None
