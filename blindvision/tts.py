import subprocess
import urllib.request
import urllib.parse
import ssl
import os
import threading

SSL_CONTEXT = ssl.create_default_context()
SSL_CONTEXT.check_hostname = False
SSL_CONTEXT.verify_mode    = ssl.CERT_NONE

AUDIO_PATH   = "/tmp/nav_speech.mp3"
PHRASES_DIR  = "/userdata/phrases"

# ── Pre-cached common phrases ─────────────────
COMMON_PHRASES = [
    "Navigation assistant starting.",
    "Ready. Scanning surroundings.",
    "Navigation stopped.",
    "Camera error.",
    "Offline mode. Using local detection.",
    "Path is clear, walk ahead safely.",
    "Stop immediately.",
    "Slow down.",
    "Proceed with caution.",
    "Person directly ahead. Slow down.",
    "Person on your left. Proceed with caution.",
    "Person on your right. Proceed with caution.",
    "Car directly ahead. Stop immediately.",
    "Obstacle directly ahead. Slow down.",
    "Face saved successfully.",
    "No face detected, try again.",
]

_speak_lock = threading.Lock()

def _phrase_file(text):
    safe = text.replace(' ', '_').replace('.', '').replace(',', '')[:50]
    return os.path.join(PHRASES_DIR, f"{safe}.mp3")

def _play_mp3(path):
    subprocess.run(
        f'ffmpeg -y -i {path} -f wav - 2>/dev/null | aplay -q',
        shell=True, timeout=30
    )

def _espeak_fallback(text):
    """Espeak works fully offline on Linux."""
    try:
        subprocess.run(
            ["espeak", "-s", "145", "-a", "180", text],
            timeout=10, capture_output=True
        )
    except Exception as e:
        print(f"[TTS] espeak failed: {e}")
        beep()

def speak(text, online=True, blocking=False):
    """Speak text aloud. Non-blocking by default."""
    if not text:
        return
    print(f"[SPEAK] {text}")

    def _do_speak():
        with _speak_lock:
            # 1. Try cached phrase
            cached = _phrase_file(text)
            if os.path.exists(cached):
                _play_mp3(cached)
                return

            # 2. Try Google TTS (online)
            if online:
                try:
                    encoded = urllib.parse.quote(text)
                    url = (f"https://translate.google.com/translate_tts"
                           f"?ie=UTF-8&q={encoded}&tl=en&client=tw-ob")
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "Mozilla/5.0"}
                    )
                    with urllib.request.urlopen(req, timeout=8, context=SSL_CONTEXT) as resp:
                        with open(AUDIO_PATH, "wb") as f:
                            f.write(resp.read())
                    _play_mp3(AUDIO_PATH)
                    return
                except Exception as e:
                    print(f"[TTS] Google TTS failed: {e}")

            # 3. espeak offline fallback
            _espeak_fallback(text)

    if blocking:
        _do_speak()
    else:
        t = threading.Thread(target=_do_speak, daemon=True)
        t.start()

def beep():
    subprocess.run(
        'ffmpeg -y -f lavfi -i sine=frequency=800:duration=0.3 -f wav - 2>/dev/null | aplay -q',
        shell=True, timeout=5
    )

def cache_phrases():
    """Pre-download common phrases so they're available offline."""
    os.makedirs(PHRASES_DIR, exist_ok=True)
    print("[TTS] Caching common phrases...")
    for phrase in COMMON_PHRASES:
        path = _phrase_file(phrase)
        if os.path.exists(path):
            continue
        try:
            encoded = urllib.parse.quote(phrase)
            url = (f"https://translate.google.com/translate_tts"
                   f"?ie=UTF-8&q={encoded}&tl=en&client=tw-ob")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10, context=SSL_CONTEXT) as resp:
                with open(path, "wb") as f:
                    f.write(resp.read())
            print(f"  [✓] {phrase}")
        except Exception as e:
            print(f"  [✗] {phrase}: {e}")
    print("[TTS] Caching done.")
