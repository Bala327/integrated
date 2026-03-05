import subprocess
from config import RKNN_DEMO_BIN, RKNN_MODEL, RKNN_DEMO_DIR, CAPTURE_PATH

HAZARD_PRIORITY = {
    'person': 'person', 'car': 'car', 'truck': 'truck',
    'bus': 'bus', 'motorcycle': 'motorcycle', 'bicycle': 'bicycle',
    'dog': 'dog', 'cat': 'cat', 'traffic light': 'traffic light',
    'stop sign': 'stop sign', 'chair': 'obstacle', 'bench': 'bench',
    'potted plant': 'obstacle', 'fire hydrant': 'fire hydrant',
    'suitcase': 'obstacle', 'backpack': 'obstacle',
}

def _position(x1, x2, img_width=640):
    center = (x1 + x2) / 2
    if center < img_width * 0.35:
        return "on your left"
    elif center > img_width * 0.65:
        return "on your right"
    return "directly ahead"

def _size(x1, y1, x2, y2, img_w=640, img_h=480):
    ratio = ((x2-x1) * (y2-y1)) / (img_w * img_h)
    if ratio > 0.3:  return "very close"
    if ratio > 0.1:  return "nearby"
    return "ahead"

def analyze_offline(frame_path=CAPTURE_PATH):
    try:
        result = subprocess.run(
            [RKNN_DEMO_BIN, RKNN_MODEL, frame_path],
            capture_output=True, timeout=10, cwd=RKNN_DEMO_DIR
        )
        output = result.stdout.decode("utf-8", errors="ignore")

        detections = []
        for line in output.splitlines():
            if "@" in line and "(" in line:
                try:
                    parts  = line.strip().split("@")
                    label  = parts[0].strip()
                    rest   = parts[1].strip()
                    coords = rest.split("(")[1].split(")")[0].split()
                    x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                    conf   = float(rest.split(")")[1].strip())
                    if label in HAZARD_PRIORITY and conf > 0.4:
                        name     = HAZARD_PRIORITY[label]
                        position = _position(x1, x2)
                        distance = _size(x1, y1, x2, y2)
                        detections.append((conf, name, position, distance))
                except:
                    continue

        if not detections:
            return "Path appears clear. Proceed carefully."

        detections.sort(reverse=True)
        parts = []
        for conf, name, position, distance in detections[:2]:
            parts.append(f"{name} {distance} {position}")
        text = ". ".join(parts)

        top = detections[0]
        if top[2] == "directly ahead" and top[3] == "very close":
            text += ". Stop immediately."
        elif top[2] == "directly ahead":
            text += ". Slow down."
        else:
            text += ". Proceed with caution."

        return text

    except subprocess.TimeoutExpired:
        return "Offline analysis timed out. Proceed carefully."
    except Exception as e:
        print(f"[OFFLINE ERROR] {e}")
        return "Offline mode. Proceed carefully."
