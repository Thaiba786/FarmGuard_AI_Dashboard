import json, base64, os, subprocess, tempfile
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.conf import settings
from pymongo import MongoClient
import tensorflow as tf
import numpy as np
import librosa

from .services.yolo_service import detect_from_b64
from .services.audio_service import detect_from_wav_bytes
from .services.behavior_service import analyze_behavior

# Mongo client for logs
client = MongoClient(settings.MONGO_URI)
db = client[settings.MONGO_DB_NAME]
logs_coll = db['detections']

# Load TensorFlow model for audio detection
AUDIO_MODEL_PATH = "models/audio/animal_sound_classifier.h5"
AUDIO_CLASSES = [
    'buffalo', 'deer', 'elephant', 'lion', 'monkey',
    'nilgai', 'pig', 'tiger', 'wild_boar'
]

try:
    audio_model = tf.keras.models.load_model(AUDIO_MODEL_PATH)
    print("✅ Loaded audio model successfully.")
except Exception as e:
    print(f"⚠️ Could not load audio model: {e}")
    audio_model = None

def dashboard(request):
    """Render the main FarmGuard dashboard."""
    return render(request, 'core/dashboard.html')

@csrf_exempt
def detect_image(request):
    """Handle image frame detection requests."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    try:
        data = json.loads(request.body)
        img_b64 = data.get('image')

        if not img_b64:
            return JsonResponse({'error': 'Missing image data'}, status=400)

        # Run YOLO detection
        detections = detect_from_b64(img_b64, conf=0.25)
        behavior = analyze_behavior(detections)

        # Save to Mongo logs
        record = {'type': 'image', 'detections': detections, 'behavior': behavior}
        logs_coll.insert_one(record)

        return JsonResponse({'detections': detections, 'behavior': behavior})

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

@csrf_exempt
def detect_audio(request):
    """Handle audio upload or real-time detection."""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)

    wav = request.FILES.get('audio')
    if wav is None:
        return JsonResponse({'error': 'No audio file provided'}, status=400)

    try:
        wav_bytes = wav.read()
        # Try existing service first
        try:
            res = detect_from_wav_bytes(wav_bytes)
        except Exception:
            import io
            y, sr = librosa.load(io.BytesIO(wav_bytes), sr=22050)
            mel = librosa.feature.melspectrogram(y=y, sr=sr)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_db = np.expand_dims(mel_db, axis=(0, -1))
            preds = audio_model.predict(mel_db)
            idx = np.argmax(preds)
            res = {'class': AUDIO_CLASSES[idx], 'confidence': float(preds[0][idx])}

        # Log detection
        logs_coll.insert_one({'type': 'audio', 'result': res})
        return JsonResponse(res)

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def logs(request):
    """Return recent detection logs."""
    items = list(logs_coll.find().sort('_id', -1).limit(200))
    for it in items:
        it['_id'] = str(it['_id'])
    return JsonResponse({'logs': items})

def audio_upload_page(request):
    """Render audio upload page."""
    result = None
    if request.method == 'POST' and request.FILES.get('audio_file'):
        file = request.FILES['audio_file']
        temp_path = os.path.join(settings.MEDIA_ROOT, file.name)
        with open(temp_path, 'wb+') as f:
            for chunk in file.chunks():
                f.write(chunk)

        y, sr = librosa.load(temp_path, sr=22050)
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = np.expand_dims(mel_db, axis=(0, -1))
        preds = audio_model.predict(mel_db)
        idx = np.argmax(preds)
        result = f"Detected: {AUDIO_CLASSES[idx]} ({preds[0][idx]*100:.2f}% confidence)"

    return render(request, 'core/audio_detection.html', {'result': result})

# -------------------- VIDEO UPLOAD VIEW --------------------
def upload_video(request):
    """
    Upload a single video file. This view writes the upload to a temp file and
    calls scripts/process_video.py (synchronously) to produce a report.json.
    """
    report = None
    if request.method == "POST" and request.FILES.get("video"):
        vid = request.FILES["video"]
        tmpdir = tempfile.mkdtemp(prefix="upload_video_")
        path = os.path.join(tmpdir, vid.name)
        with open(path, "wb") as f:
            for chunk in vid.chunks():
                f.write(chunk)

        out_json = os.path.join(tmpdir, "report.json")
        # call the script (synchronous) - ensure correct python interpreter
        cmd = [
            os.path.join(settings.BASE_DIR, "venv", "Scripts", "python.exe")
            if os.name == "nt" else "python",
            os.path.join(settings.BASE_DIR, "scripts", "process_video.py"),
            path,
            "--frame_interval", "2",
            "--audio_segment", "3",
            "--out", out_json
        ]
        try:
            subprocess.run(cmd, check=True)
            with open(out_json, "r", encoding="utf-8") as fh:
                report = json.load(fh)
        except subprocess.CalledProcessError as e:
            report = {"error": f"process_video.py failed: {e}"}
        except Exception as e:
            report = {"error": str(e)}

    return render(request, "core/video_upload.html", {"report": report})
