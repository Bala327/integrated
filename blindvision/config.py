# ─────────────────────────────────────────────
#   SMART VISION GLASS - CONFIG
#   Luckfox Pico Ultra W
# ─────────────────────────────────────────────

# ── Gemini API ────────────────────────────────
GEMINI_API_KEY = "AIzaSyCEnp6rhXppKWhePKlY28O6ZY7JvW-Ly-Y"
GEMINI_MODEL   = "gemini-2.5-flash-lite"
MAX_TOKENS     = 60

# ── Camera ────────────────────────────────────
RTSP_URL       = "rtsp://127.0.0.1:554/live/0"   # Luckfox MIPI → RTSP
CAPTURE_PATH   = "/tmp/nav_frame.jpg"
STREAM_PID_FILE= "/tmp/cam_stream.pid"

# ── Face Recognition ──────────────────────────
FACE_DB_FILE        = "/userdata/face_database.pkl"
KNOWN_FACES_FOLDER  = "/userdata/known_faces"
FACE_MODEL_DETECTOR = "/userdata/models/face_detection_yunet_2023mar.onnx"
FACE_MODEL_RECOG    = "/userdata/models/face_recognition_sface_2021dec.onnx"
FACE_MATCH_THRESHOLD= 0.55   # raise to 0.60 if false matches, lower to 0.50 if misses

# ── GPIO Button (for saving new faces) ────────
SAVE_BUTTON_GPIO    = 17     # GPIO pin number on Luckfox

# ── Timing ────────────────────────────────────
CAPTURE_INTERVAL        = 6   # seconds between Gemini scene scans
FACE_SCAN_INTERVAL      = 1   # seconds between face detection passes
FACE_ANNOUNCE_COOLDOWN  = 8   # seconds before repeating same person's name

# ── Distance Estimation ───────────────────────
KNOWN_FACE_WIDTH_CM = 14.0
FOCAL_LENGTH        = 600     # calibrate: stand 100cm away, update this value

# ── Offline RKNN (fallback) ───────────────────
RKNN_DEMO_BIN  = "/userdata/rknn_yolov5_demo"
RKNN_MODEL     = "/root/yolov5.rknn"
RKNN_DEMO_DIR  = "/userdata"
