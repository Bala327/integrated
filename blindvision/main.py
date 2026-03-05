"""
╔══════════════════════════════════════════════════════╗
║         SMART VISION GLASS - MAIN                   ║
║         Luckfox Pico Ultra W                        ║
║                                                      ║
║  Flow:                                               ║
║  1. Every frame  → Face detection (LOCAL, fast)      ║
║     Known face   → Speak name + distance             ║
║     Unknown face → Let Gemini handle scene           ║
║     No face      → Gemini scene analysis             ║
║  2. Button press → Save new face to DB               ║
║  3. Offline mode → RKNN YOLOv5 fallback              ║
╚══════════════════════════════════════════════════════╝
"""

import time
import threading
import os
import sys

from config import (
    CAPTURE_INTERVAL, FACE_SCAN_INTERVAL,
    FACE_ANNOUNCE_COOLDOWN, SAVE_BUTTON_GPIO
)
from camera        import capture_frame_bgr, capture_jpeg_b64, start_stream, stop_stream
from face_engine   import FaceEngine
from face_db       import add_person, find_match, list_persons
from vision        import analyze
from offline_vision import analyze_offline
from tts           import speak, beep, cache_phrases
from utils         import check_internet

# ── Try to import GPIO (only available on Luckfox hardware) ──
try:
    import RPi.GPIO as GPIO
    GPIO_AVAILABLE = True
except ImportError:
    GPIO_AVAILABLE = False
    print("[WARN] RPi.GPIO not found — button save disabled (testing mode)")


# ─────────────────────────────────────────────────────────
#  STATE
# ─────────────────────────────────────────────────────────
last_announced   = {}   # {name: timestamp}  cooldown tracker
save_requested   = False  # set True by GPIO interrupt


# ─────────────────────────────────────────────────────────
#  GPIO SETUP
# ─────────────────────────────────────────────────────────
def _button_pressed_cb(channel):
    global save_requested
    save_requested = True
    print("[BUTTON] Save button pressed!")

def setup_gpio():
    if not GPIO_AVAILABLE:
        return
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SAVE_BUTTON_GPIO, GPIO.IN, pull_up_down=GPIO.PUD_UP)
    GPIO.add_event_detect(
        SAVE_BUTTON_GPIO,
        GPIO.FALLING,
        callback=_button_pressed_cb,
        bouncetime=300
    )
    print(f"[GPIO] Save button ready on GPIO{SAVE_BUTTON_GPIO}")


# ─────────────────────────────────────────────────────────
#  FACE DETECTION THREAD
#  Runs fast (every FACE_SCAN_INTERVAL seconds)
#  Completely independent of Gemini
# ─────────────────────────────────────────────────────────
def face_detection_loop(face_engine, online_flag):
    global save_requested

    print("[FACE THREAD] Starting...")

    while True:
        try:
            frame = capture_frame_bgr()
            if frame is None:
                time.sleep(1)
                continue

            faces = face_engine.detect(frame)

            if not faces:
                time.sleep(FACE_SCAN_INTERVAL)
                continue

            # ── Save new face if button was pressed ──────────
            if save_requested:
                save_requested = False
                face      = faces[0]
                emb       = face_engine.embedding(frame, face)
                face_crop = face_engine.crop_face(frame, face)
                speak("Who is this person? Check terminal.", online=online_flag[0])
                name = input("\n[SAVE] Enter name for this person: ").strip()
                if name:
                    add_person(name, emb, face_crop)
                    speak(f"{name} saved successfully.", online=online_flag[0])
                else:
                    speak("No name entered. Not saved.", online=online_flag[0])
                time.sleep(FACE_SCAN_INTERVAL)
                continue

            # ── Recognise each face in frame ─────────────────
            known_found = False
            for face in faces:
                try:
                    emb          = face_engine.embedding(frame, face)
                    name, score  = find_match(emb)
                    _, _, fw, _  = face_engine.face_box(face)
                    dist         = face_engine.estimate_distance(fw)

                    if name:
                        known_found = True
                        now = time.time()
                        # Only announce if cooldown has passed
                        if now - last_announced.get(name, 0) > FACE_ANNOUNCE_COOLDOWN:
                            if dist:
                                msg = f"{name} is {dist} metres away."
                            else:
                                msg = f"{name} is nearby."
                            speak(msg, online=online_flag[0])
                            last_announced[name] = now
                            print(f"[FACE] ✓ {msg}")
                    else:
                        print(f"  [FACE] Unknown person (score={score:.3f})")

                except Exception as e:
                    print(f"[FACE ERROR] {e}")

        except Exception as e:
            print(f"[FACE THREAD ERROR] {e}")

        time.sleep(FACE_SCAN_INTERVAL)


# ─────────────────────────────────────────────────────────
#  GEMINI SCENE ANALYSIS THREAD
#  Runs slower (every CAPTURE_INTERVAL seconds)
#  Skips when a known face was recently announced
# ─────────────────────────────────────────────────────────
def scene_analysis_loop(face_engine, online_flag):
    print("[SCENE THREAD] Starting...")
    last_gemini_call = 0

    while True:
        try:
            now = time.time()

            # Respect interval
            if now - last_gemini_call < CAPTURE_INTERVAL:
                time.sleep(1)
                continue

            # Skip Gemini if a known face was announced very recently
            # (face thread already handled this moment)
            most_recent_face = max(last_announced.values()) if last_announced else 0
            if now - most_recent_face < CAPTURE_INTERVAL:
                print("[SCENE] Known person recently detected — skipping Gemini this cycle")
                time.sleep(CAPTURE_INTERVAL)
                continue

            # Get frame for Gemini
            image_b64 = capture_jpeg_b64()
            if image_b64 is None:
                speak("Camera error.", online=online_flag[0])
                time.sleep(2)
                continue

            beep()
            last_gemini_call = time.time()
            online_flag[0]   = check_internet()

            if online_flag[0]:
                instruction = analyze(image_b64)
                speak(instruction or "Could not read scene.", online=True)
            else:
                print("[SCENE] Offline — using RKNN YOLOv5")
                speak("Offline mode. Using local detection.", online=False)
                instruction = analyze_offline()
                speak(instruction, online=False)

        except Exception as e:
            print(f"[SCENE THREAD ERROR] {e}")
            time.sleep(2)


# ─────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────
def run():
    print("\n" + "="*52)
    print("   SMART VISION GLASS STARTING...")
    print("="*52)

    # Check internet once at startup
    online = check_internet()
    online_flag = [online]   # mutable so threads can update it
    print(f"[NET] Internet: {'Online' if online else 'Offline'}")

    # Cache common phrases in background
    if online:
        threading.Thread(target=cache_phrases, daemon=True).start()

    # Load face models
    print("[INIT] Loading face recognition models...")
    face_engine = FaceEngine()
    persons = list_persons()
    print(f"[INIT] Known persons in DB: {persons if persons else 'None — add with button'}")

    # Setup GPIO button
    setup_gpio()

    # Start camera stream
    print("[INIT] Starting camera stream...")
    start_stream()

    speak("Navigation assistant starting.", online=online)
    speak("Ready. Scanning surroundings.", online=online)

    # ── Launch two threads ────────────────────────────────
    # Thread 1: Fast face detection (every 1s)
    face_thread = threading.Thread(
        target=face_detection_loop,
        args=(face_engine, online_flag),
        daemon=True,
        name="FaceDetection"
    )

    # Thread 2: Slower Gemini scene analysis (every 6s)
    scene_thread = threading.Thread(
        target=scene_analysis_loop,
        args=(face_engine, online_flag),
        daemon=True,
        name="SceneAnalysis"
    )

    face_thread.start()
    scene_thread.start()

    print("[READY] Both threads running.\n")
    print("  Face detection : every 1s (local, fast)")
    print("  Scene analysis : every 6s (Gemini)")
    print("  Button GPIO{}  : save new face".format(SAVE_BUTTON_GPIO))
    print("\nPress Ctrl+C to stop.\n")

    # Keep main thread alive, handle shutdown
    try:
        while True:
            # Refresh internet status every 30s
            time.sleep(30)
            online_flag[0] = check_internet()

    except KeyboardInterrupt:
        print("\n[EXIT] Stopping Smart Vision Glass...")
        speak("Navigation stopped.", online=online_flag[0], blocking=True)
        stop_stream()
        if GPIO_AVAILABLE:
            GPIO.cleanup()
        print("[EXIT] Done.")


if __name__ == "__main__":
    run()
