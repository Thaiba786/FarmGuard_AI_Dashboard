import os
import io
import base64
import numpy as np
from PIL import Image

try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODEL_PATH = os.path.join(BASE_DIR, 'models_store', 'yolo_best.pt')

_model = None


def _pil_from_b64(b64_string):
    """Convert base64 string to PIL image."""
    if ',' in b64_string:
        _, b64data = b64_string.split(',', 1)
    else:
        b64data = b64_string
    img_bytes = base64.b64decode(b64data)
    return Image.open(io.BytesIO(img_bytes)).convert('RGB')


def get_model():
    """Load YOLOv8 model (trained or fallback)."""
    global _model
    if _model is None:
        if YOLO is None:
            raise RuntimeError("Ultralytics not installed. Run: pip install ultralytics torch pillow numpy")

        if os.path.exists(MODEL_PATH):
            print(f"[INFO] Loading trained YOLO model: {MODEL_PATH}")
            _model = YOLO(MODEL_PATH)
        else:
            print("[WARN] Trained model not found — using default yolov8n.pt")
            _model = YOLO('yolov8n.pt')
    return _model


def detect_from_b64(b64_string, conf=0.25, imgsz=640):
    """Run YOLO detection from base64 image input."""
    model = get_model()
    img = _pil_from_b64(b64_string)
    img_arr = np.array(img)[..., ::-1]  # RGB → BGR

    results = model.predict(source=img_arr, conf=conf, imgsz=imgsz, verbose=False)
    detections = []

    for r in results:
        boxes = getattr(r, 'boxes', None)
        if boxes is None:
            continue

        for box in boxes:
            cls_idx = int(box.cls.cpu().numpy()[0])
            conf_score = float(box.conf.cpu().numpy()[0])
            label = model.names.get(cls_idx, str(cls_idx))
            xyxy = box.xyxy.cpu().numpy()[0].tolist()

            detections.append({
                'class': label,
                'class_id': cls_idx,
                'confidence': conf_score,
                'box': xyxy
            })

    return detections
