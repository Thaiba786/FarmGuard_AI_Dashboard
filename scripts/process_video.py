# scripts/process_video.py
"""
Simple prototype to analyze one video file:
python scripts/process_video.py /path/to/video.mp4 --frame_interval 2 --audio_segment 3 --out /tmp/report.json
"""
import os
import sys
import cv2
import json
import base64
import argparse
import tempfile
import subprocess
import numpy as np

# try to import detection helpers (must be importable from Django app root)
try:
    from core.services.yolo_service import detect_from_b64
except Exception:
    # if module path not found, try relative import via sys.path
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from core.services.yolo_service import detect_from_b64

# lazy TF import for audio model
_audio_model = None
AUDIO_CLASSES = [
    'buffalo', 'deer', 'elephant', 'lion', 'monkey',
    'nilgai', 'pig', 'tiger', 'wild_boar'
]

def load_audio_model(path):
    global _audio_model
    if _audio_model is None and os.path.exists(path):
        import tensorflow as tf
        _audio_model = tf.keras.models.load_model(path)
    return _audio_model

def frame_to_b64(frame):
    _, buf = cv2.imencode('.jpg', frame)
    return base64.b64encode(buf).decode('utf-8')

def run_video_frame_detection(video_path, frame_interval):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / fps if fps else 0
    results = []
    t = 0.0
    while True:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ret, frame = cap.read()
        if not ret:
            break
        jpg_b64 = frame_to_b64(frame)
        # call your yolo detector
        try:
            det = detect_from_b64(jpg_b64, conf=0.25)
        except Exception as e:
            det = {'error': str(e)}
        results.append({'time_s': float(t), 'detections': det})
        t += frame_interval
        if t > duration_s:
            break
    cap.release()
    return results, duration_s

def extract_audio_to_wav(video_path, out_wav):
    # require ffmpeg available in PATH
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", out_wav]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def run_audio_segment_detection(wav_path, segment_s, audio_model_path=None):
    import librosa
    import numpy as np
    y, sr = librosa.load(wav_path, sr=22050)
    seg_len = int(segment_s * sr)
    results = []
    model = load_audio_model(audio_model_path) if audio_model_path else None
    for i in range(0, len(y), seg_len):
        seg = y[i:i+seg_len]
        if len(seg) < seg_len:
            seg = np.pad(seg, (0, max(0, seg_len - len(seg))))
        mel = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max) if np.max(np.abs(mel)) > 0 else librosa.power_to_db(mel+1e-9)
        if model is not None:
            X = np.expand_dims(mel_db, axis=(0, -1))
            preds = model.predict(X)
            idx = int(np.argmax(preds, axis=1)[0])
            results.append({
                'segment_index': i // seg_len,
                'time_s': (i / sr),
                'class': AUDIO_CLASSES[idx],
                'confidence': float(preds[0][idx])
            })
        else:
            results.append({
                'segment_index': i // seg_len,
                'time_s': (i / sr),
                'class': None,
                'confidence': None
            })
    return results

def summarize(image_hits, audio_hits):
    # simple summary: count per class
    summary = {}
    for it in image_hits:
        dets = it.get('detections') or []
        # detections expected to be list of objects with 'class'
        for d in (dets if isinstance(dets, list) else []):
            cls = d.get('class') or d.get('label') or 'unknown'
            summary.setdefault(cls, {'image_count':0, 'image_times':[], 'audio_count':0, 'audio_times':[]})
            summary[cls]['image_count'] += 1
            summary[cls]['image_times'].append(it['time_s'])
    for a in audio_hits:
        cls = a.get('class') or 'unknown'
        summary.setdefault(cls, {'image_count':0, 'image_times':[], 'audio_count':0, 'audio_times':[]})
        summary[cls]['audio_count'] += 1
        summary[cls]['audio_times'].append(a['time_s'])
    # convert to list
    out = []
    for cls, info in summary.items():
        out.append({
            'class': cls,
            'image_count': info['image_count'],
            'audio_count': info['audio_count'],
            'image_times': info['image_times'],
            'audio_times': info['audio_times']
        })
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="video path")
    parser.add_argument("--frame_interval", type=float, default=2.0)
    parser.add_argument("--audio_segment", type=float, default=3.0)
    parser.add_argument("--out", default="report.json")
    parser.add_argument("--audio_model", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "audio", "animal_sound_classifier.h5"))
    args = parser.parse_args()

    video_path = args.video
    frame_interval = args.frame_interval
    audio_segment = args.audio_segment
    out_json = args.out

    print("Processing video:", video_path)
    image_hits, duration = run_video_frame_detection(video_path, frame_interval)
    # extract audio
    tmp_wav = tempfile.mktemp(suffix=".wav")
    try:
        extract_audio_to_wav(video_path, tmp_wav)
        audio_hits = run_audio_segment_detection(tmp_wav, audio_segment, args.audio_model)
    except Exception as e:
        audio_hits = [{'error': str(e)}]

    report = {
        'video': os.path.basename(video_path),
        'duration_s': duration,
        'frame_interval': frame_interval,
        'audio_segment_s': audio_segment,
        'image_hits': image_hits,
        'audio_hits': audio_hits,
        'summary': summarize(image_hits, audio_hits)
    }

    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    # cleanup
    if os.path.exists(tmp_wav):
        try:
            os.remove(tmp_wav)
        except Exception:
            pass
    print("Report written to", out_json)

if __name__ == "__main__":
    main()
