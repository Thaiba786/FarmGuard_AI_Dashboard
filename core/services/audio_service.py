
import os, io, numpy as np, torch
from pydub import AudioSegment
import librosa
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
MODEL_PATH = os.path.join(BASE, 'models_store', 'audio_model.pth')
_label_map = {0:'buffalo',1:'pig',2:'lion',3:'tiger',4:'wild_boar',5:'elephant',6:'deer',7:'nilgai',8:'monkey'}
_audio_model = None

def _ensure_wav_bytes(file_bytes, filename='audio.webm'):
    # pydub can handle many formats if ffmpeg installed.
    try:
        seg = AudioSegment.from_file(io.BytesIO(file_bytes))
        out = io.BytesIO()
        seg.export(out, format='wav')
        return out.getvalue()
    except Exception as e:
        # fallback: assume already wav
        return file_bytes

def load_model():
    global _audio_model
    if _audio_model is None:
        # define same model used during training
        class SmallAudioCNN(torch.nn.Module):
            def __init__(self, n_classes=9):
                super().__init__()
                self.conv = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 16, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(16, 32, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2)
                )
                self.fc = torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(32*32*32, 128),
                    torch.nn.ReLU(),
                    torch.nn.Linear(128, n_classes)
                )
            def forward(self, x):
                x = self.conv(x)
                x = self.fc(x)
                return x
        model = SmallAudioCNN(n_classes=len(_label_map))
        if os.path.exists(MODEL_PATH):
            model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
        model.eval()
        _audio_model = model
    return _audio_model

def wav_bytes_to_mel(wav_bytes, sr=22050, n_mels=128):
    wav_bytes = _ensure_wav_bytes(wav_bytes)
    try:
        y, _ = librosa.load(io.BytesIO(wav_bytes), sr=sr)
    except Exception:
        # fallback: write to temporary file
        import tempfile
        tf = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        tf.write(wav_bytes); tf.flush(); tf.close()
        y, _ = librosa.load(tf.name, sr=sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # normalize and crop/pad to (128,128)
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
    if mel_db.shape[1] < 128:
        mel_db = np.pad(mel_db, ((0,0),(0,128-mel_db.shape[1])), mode='constant')
    else:
        mel_db = mel_db[:,:128]
    return mel_db

def detect_from_wav_bytes(wav_bytes):
    model = load_model()
    mel = wav_bytes_to_mel(wav_bytes)  # shape (128,128)
    x = torch.tensor(mel).float().unsqueeze(0).unsqueeze(0)  # (1,1,128,128)
    with torch.no_grad():
        logits = model(x)
        probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()[0]
        idx = int(probs.argmax())
        return {'label': _label_map[idx], 'confidence': float(probs[idx]), 'probs': probs.tolist()}
