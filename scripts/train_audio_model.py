import os
import numpy as np
import tensorflow as tf
import librosa
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from pathlib import Path

# --- Settings ---
AUG_ROOT = Path("data/audio/augmented")  # Use augmented audio if exists
CLASSES = [
    'buffalo', 'pig', 'lion', 'tiger', 'wild_boar',
    'elephant', 'deer', 'nilgai', 'monkey', 'no_animal'
]
SR = 22050
DURATION = 3.0
SAMPLES = int(SR * DURATION)
MIN_SAMPLES_PER_CLASS = 2  # Minimum samples to allow stratified split

def extract_mel(path):
    """Convert wav to Mel spectrogram."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) > SAMPLES:
        y = y[:SAMPLES]
    else:
        y = np.pad(y, (0, max(0, SAMPLES - len(y))))
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-9)
    return mel_db.astype(np.float32)

def load_dataset():
    X, y = [], []
    used_classes = []
    for idx, cls in enumerate(CLASSES):
        folder = AUG_ROOT / cls
        if not folder.exists():
            print(f"⚠️ Folder missing: {cls}, skipping")
            continue
        files = list(folder.glob("*.wav"))
        if len(files) < MIN_SAMPLES_PER_CLASS:
            print(f"⚠️ Not enough samples for class '{cls}' ({len(files)}), skipping")
            continue
        print(f"📂 Loading {cls}: {len(files)} files")
        used_classes.append(cls)
        for f in files:
            try:
                mel = extract_mel(f)
                X.append(mel)
                y.append(idx)
            except Exception as e:
                print(f"⚠️ Failed: {f} ({e})")
    X = np.array(X)
    y = np.array(y)
    print(f"\n✅ Dataset ready: {X.shape}, labels: {len(np.unique(y))}")
    os.makedirs("data/audio/processed", exist_ok=True)
    np.savez_compressed("data/audio/processed/dataset_audio.npz", X=X, y=y)
    return X, y, used_classes

# --- Load or build dataset ---
os.makedirs("data/audio/processed", exist_ok=True)
if not os.path.exists("data/audio/processed/dataset_audio.npz"):
    X, y, used_classes = load_dataset()
else:
    data = np.load("data/audio/processed/dataset_audio.npz", allow_pickle=True)
    X, y = data["X"], data["y"]
    used_classes = [CLASSES[i] for i in np.unique(y)]

# --- Reshape for CNN ---
X = X[..., np.newaxis]

# --- Safe train/test split ---
num_classes = len(np.unique(y))
test_size = max(1, int(0.2 * len(X)))  # Ensure at least 1 sample
if test_size < num_classes:
    print(f"⚠️ Dataset too small for stratified split ({len(X)} samples, {num_classes} classes)")
    print("Using random split instead")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

# --- CNN Model ---
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=X_train.shape[1:]),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# --- Train ---
history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                    epochs=25, batch_size=8, verbose=1)

# --- Evaluate ---
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# --- Save model ---
os.makedirs("models/audio", exist_ok=True)
model.save("models/audio/animal_sound_classifier.h5")
print("✅ Model saved to models/audio/animal_sound_classifier.h5")
