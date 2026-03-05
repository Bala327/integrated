# Smart Vision Glass — Integrated System
## Luckfox Pico Ultra W

---

## Project Structure
```
blindvision/
├── main.py              ← Entry point — run this
├── config.py            ← All settings (API key, GPIO, thresholds)
├── camera.py            ← RTSP stream capture from Luckfox camera
├── face_engine.py       ← Face detection + recognition (OpenCV)
├── face_db.py           ← Face database (pickle, stored in /userdata)
├── vision.py            ← Gemini API scene analysis
├── offline_vision.py    ← RKNN YOLOv5 fallback (no internet)
├── tts.py               ← Text to speech (Google TTS + espeak fallback)
├── utils.py             ← Internet check
├── requirements.txt
└── models/              ← Download face models here
    ├── face_detection_yunet_2023mar.onnx
    └── face_recognition_sface_2021dec.onnx
```

---

## How It Works

```
USB Camera (RTSP stream)
        │
        ├──► THREAD 1: Face Detection (every 1s — LOCAL, no internet)
        │         │
        │    Known person? ──► Speak "Name is X metres away"
        │    Unknown?      ──► Silent (let Gemini handle)
        │    Button press? ──► Save face to database
        │
        └──► THREAD 2: Scene Analysis (every 6s)
                  │
             Known face announced recently? ──► SKIP (already told user)
                  │
             Online? ──► Gemini API ──► Speak navigation instruction
             Offline? ──► RKNN YOLOv5 ──► Speak navigation instruction
```

---

## Setup on Luckfox

### 1. Install dependencies
```bash
pip install opencv-contrib-python numpy
sudo apt install espeak ffmpeg
```

### 2. Download face models
```bash
mkdir -p /userdata/models
wget https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx \
     -O /userdata/models/face_detection_yunet_2023mar.onnx

wget https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx \
     -O /userdata/models/face_recognition_sface_2021dec.onnx
```

### 3. Set your Gemini API key in config.py
```python
GEMINI_API_KEY = "your_key_here"
```

### 4. Run
```bash
cd /userdata/blindvision
python main.py
```

---

## Adding Known Persons

**On Luckfox (hardware button):**
- Press the button connected to GPIO17
- System speaks "Who is this person?"
- Type the name in terminal → Enter
- Press button 3–5 times per person for better accuracy

**Adjust GPIO pin in config.py:**
```python
SAVE_BUTTON_GPIO = 17   # change to your pin
```

---

## Tuning

| Setting | File | Default | Change if... |
|---------|------|---------|--------------|
| `FACE_MATCH_THRESHOLD` | config.py | 0.55 | False matches → raise to 0.60 |
| `FACE_ANNOUNCE_COOLDOWN` | config.py | 8s | Too repetitive → raise |
| `CAPTURE_INTERVAL` | config.py | 6s | Too slow/fast → adjust |
| `FOCAL_LENGTH` | config.py | 600 | Distance wrong → calibrate |

### Calibrate distance:
Stand exactly 100cm from camera. Note the face pixel width from terminal output.
Then: `FOCAL_LENGTH = face_pixel_width * 100 / 14.0`
