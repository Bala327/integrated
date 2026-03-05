import cv2
import os
import sys
from config import FACE_MODEL_DETECTOR, FACE_MODEL_RECOG, KNOWN_FACE_WIDTH_CM, FOCAL_LENGTH

class FaceEngine:
    def __init__(self):
        if not os.path.exists(FACE_MODEL_DETECTOR):
            print(f"[FACE] ERROR: Missing {FACE_MODEL_DETECTOR}")
            print("       Download: https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
            sys.exit(1)
        if not os.path.exists(FACE_MODEL_RECOG):
            print(f"[FACE] ERROR: Missing {FACE_MODEL_RECOG}")
            print("       Download: https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx")
            sys.exit(1)

        print("[FACE] Loading detection model...")
        self.detector = cv2.FaceDetectorYN.create(
            FACE_MODEL_DETECTOR, "", (640, 480),
            score_threshold=0.5,
            nms_threshold=0.3,
            top_k=5000
        )
        print("[FACE] Loading recognition model...")
        self.recognizer = cv2.FaceRecognizerSF.create(
            FACE_MODEL_RECOG, ""
        )
        print("[FACE] Models ready ✓")

    def detect(self, frame):
        """Detect all faces in frame. Returns list of face detections."""
        if frame is None:
            return []
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces if faces is not None else []

    def embedding(self, frame, face):
        """Get face embedding vector for recognition."""
        aligned = self.recognizer.alignCrop(frame, face)
        return self.recognizer.feature(aligned)

    def face_box(self, face):
        """Return (x, y, w, h) of face bounding box."""
        return int(face[0]), int(face[1]), int(face[2]), int(face[3])

    def estimate_distance(self, face_pixel_width):
        """Estimate real-world distance in metres from face width in pixels."""
        if face_pixel_width == 0:
            return None
        dist_cm = (KNOWN_FACE_WIDTH_CM * FOCAL_LENGTH) / face_pixel_width
        return round(dist_cm / 100, 1)

    def crop_face(self, frame, face, pad=20):
        """Crop face region from frame with padding."""
        x, y, w, h = self.face_box(face)
        fh, fw = frame.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(fw, x + w + pad)
        y2 = min(fh, y + h + pad)
        return frame[y1:y2, x1:x2]
