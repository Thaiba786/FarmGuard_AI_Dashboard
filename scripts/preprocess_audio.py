import os
import librosa
import numpy as np
from tqdm import tqdm

# --- CONFIG ---
CLASSES = ['buffalo','pig','lion','tiger','wild_boar','elephant','deer','nilgai','monkey']
RAW_ROOT = "data/audio/raw"
OUT_ROOT = "data/audio/processed"
SAMPLE_RATE = 22050
DURATION = 3   # seconds (shortened to match train_audio_model)
SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION

# --- FUNCTIONS ---
def process_audio_file(path):
    """Load audio, trim/pad to fixed length, and create mel-spectrogram."""
    try:
        y, sr = librosa.load(path, sr=SAMPLE_RATE)
        if len(y) > SAMPLES_PER_TRACK:
            y = y[:SAMPLES_PER_TRACK]
        else:
            y = np.pad(y, (0, max(0, SAMPLES_PER_TRACK - len(y))))
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-9)
        return mel_db.astype(np.float32)
    except Exception as e:
        print(f"Error processing {path}: {e}")
        return None


def create_dataset():
    """Process all audio files and save as NumPy arrays."""
    X, y = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(RAW_ROOT, cls)
        if not os.path.exists(folder):
            print(f"⚠️ Folder missing: {folder}")
            continue

        for file in tqdm(os.listdir(folder), desc=f"Processing {cls}"):
            if not file.lower().endswith(('.mp3', '.wav', '.m4a')):
                continue
            path = os.path.join(folder, file)
            mel = process_audio_file(path)
            if mel is not None:
                X.append(mel)
                y.append(idx)

    X = np.array(X)
    y = np.array(y)
    os.makedirs(OUT_ROOT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT_ROOT, "dataset_audio.npz"), X=X, y=y)
    print(f"\n✅ Saved preprocessed dataset to {OUT_ROOT}/dataset_audio.npz")
    return X, y


# --- MAIN ---
if __name__ == "__main__":
    os.makedirs(OUT_ROOT, exist_ok=True)
    create_dataset()
