# scripts/augment_audio.py
import os, random, math
import librosa, soundfile as sf
import numpy as np
from pathlib import Path
from tqdm import tqdm
from pydub import AudioSegment

# ---- Settings ----
SR = 22050
DURATION = 3.0                 # seconds for each clip
SAMPLES = int(SR * DURATION)
CLASSES = [
    'buffalo', 'pig', 'lion', 'tiger', 'wild_boar',
    'elephant', 'deer', 'nilgai', 'monkey', 'no_animal'
]
RAW_ROOT = Path("data/audio/raw")
AUG_ROOT = Path("data/audio/augmented")
TARGET_PER_CLASS = 100         # total per class
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---- Utils ----
def convert_to_wav_if_needed(path):
    """Convert mp3/mp4/m4a/webm/flac to wav if needed."""
    if path.suffix.lower() == ".wav":
        return str(path)
    wav_path = path.with_suffix(".wav")
    try:
        audio = AudioSegment.from_file(path)
        audio.export(wav_path, format="wav")
        return str(wav_path)
    except Exception as e:
        print(f"⚠️ Failed to convert {path}: {e}")
        return None

def load_and_fix(path):
    y, sr = librosa.load(path, sr=SR, mono=True)
    # Trim/pad to fixed length
    if len(y) > SAMPLES:
        y = y[:SAMPLES]
    else:
        y = np.pad(y, (0, max(0, SAMPLES - len(y))))
    return y

# ---- Augmentations ----
def pitch_shift(y):
    steps = random.uniform(-2.5, 2.5)
    return librosa.effects.pitch_shift(y, SR, steps)

def time_stretch(y):
    rate = random.uniform(0.9, 1.12)
    try:
        y2 = librosa.effects.time_stretch(y, rate)
    except Exception:
        return y
    if len(y2) > SAMPLES:
        return y2[:SAMPLES]
    return np.pad(y2, (0, max(0, SAMPLES - len(y2))))

def add_noise(y):
    noise_amp = 0.004 * np.random.uniform() * np.max(np.abs(y) + 1e-9)
    return y + noise_amp * np.random.normal(size=y.shape[0])

def shift_time(y):
    max_shift = int(0.2 * SR)
    shift = random.randint(-max_shift, max_shift)
    return np.roll(y, shift)

def change_volume(y):
    gain = random.uniform(0.7, 1.3)
    return np.clip(y * gain, -1.0, 1.0)

AUG_FUNCS = [pitch_shift, time_stretch, add_noise, shift_time, change_volume]

def make_augmented(y, n_variants):
    outs = []
    for _ in range(n_variants):
        y_aug = y.copy()
        funcs = random.sample(AUG_FUNCS, k=random.choice([1,2,3]))
        for f in funcs:
            try:
                y_aug = f(y_aug)
            except Exception:
                pass
        # normalize to -1..1
        maxv = np.max(np.abs(y_aug)) + 1e-9
        y_aug = (y_aug / maxv).astype(np.float32)
        if len(y_aug) > SAMPLES:
            y_aug = y_aug[:SAMPLES]
        else:
            y_aug = np.pad(y_aug, (0, max(0, SAMPLES - len(y_aug))))
        outs.append(y_aug)
    return outs

# ---- Main run ----
def run():
    AUG_ROOT.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        src = RAW_ROOT / cls
        dst = AUG_ROOT / cls
        dst.mkdir(parents=True, exist_ok=True)
        files = [p for p in src.iterdir() if p.suffix.lower() in ('.wav','.mp3','.m4a','.webm','.flac')]
        print(f"\n🎧 Class {cls}: found {len(files)} original files")
        if not files:
            continue

        originals = []
        for f in files:
            conv_path = convert_to_wav_if_needed(f)
            if not conv_path:
                continue
            y = load_and_fix(conv_path)
            base = f.stem
            outp = dst / f"{base}_orig.wav"
            sf.write(outp, y, SR)
            originals.append((base, y))

        cur_count = len(originals)
        need = max(0, TARGET_PER_CLASS - cur_count)
        per_source = math.ceil(need / max(1, len(originals)))
        print(f"🔁 Generating {need} augmentations (~{per_source} per original)")

        for base, y in tqdm(originals, desc=f"Augmenting {cls}"):
            variants = make_augmented(y, per_source)
            for i, y_aug in enumerate(variants):
                outp = dst / f"{base}_aug_{i}.wav"
                sf.write(outp, y_aug, SR)
    print("\n✅ Augmentation complete. Files stored in data/audio/augmented/<class>/")

if __name__ == "__main__":
    run()
