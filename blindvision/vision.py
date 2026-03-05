import urllib.request
import urllib.error
import json
import ssl
import time
from config import GEMINI_API_KEY, GEMINI_MODEL, MAX_TOKENS

SSL_CONTEXT = ssl.create_default_context()
SSL_CONTEXT.check_hostname = False
SSL_CONTEXT.verify_mode    = ssl.CERT_NONE

# Prompt tuned for blind navigation — concise, action-first
PROMPT = """You are a navigation assistant for a blind person.
Look at the image and respond in exactly 2 short sentences.
Sentence 1: Describe the most important obstacle or hazard and its position (left, right, ahead).
Sentence 2: Give one clear action (stop, move left, move right, walk ahead, slow down).
If path is clear say only: Path is clear, walk ahead safely.
Name objects specifically: car, person, steps, pole, dog, wall, puddle, bicycle.
Never say 'I see' or 'the image shows'. Max 25 words total."""

def analyze(image_b64, retries=3, delay=15):
    """Send frame to Gemini and get navigation instruction."""
    for attempt in range(retries):
        try:
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
                   f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}")

            payload = json.dumps({
                "contents": [{
                    "parts": [
                        {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                        {"text": PROMPT}
                    ]
                }],
                "generationConfig": {"maxOutputTokens": MAX_TOKENS}
            }).encode("utf-8")

            req = urllib.request.Request(
                url, data=payload,
                headers={"content-type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=15, context=SSL_CONTEXT) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                text   = result["candidates"][0]["content"]["parts"][0]["text"].strip()
                print(f"[GEMINI] {text}")
                return text

        except urllib.error.HTTPError as e:
            if e.code == 429:
                print(f"[GEMINI] Rate limit. Waiting {delay}s (attempt {attempt+1}/{retries})")
                time.sleep(delay)
            else:
                print(f"[GEMINI] HTTP {e.code}")
                return None
        except urllib.error.URLError as e:
            print(f"[GEMINI] Network error: {e}")
            return None
        except Exception as e:
            print(f"[GEMINI ERROR] {e}")
            return None

    return None
