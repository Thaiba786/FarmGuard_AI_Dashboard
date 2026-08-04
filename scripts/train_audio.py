
#!/usr/bin/env python3
# Simple training script for the SmallAudioCNN used in audio_service.py
import os, glob, argparse, random
import numpy as np, torch, librosa
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F

LABELS = ['buffalo','pig','lion','tiger','wild_boar','elephant','deer','nilgai','monkey']

class AudioDataset(Dataset):
    def __init__(self, root_dir, sr=22050):
        self.samples = []
        for idx,label in enumerate(LABELS):
            p = os.path.join(root_dir, label)
            files = glob.glob(os.path.join(p, '*.wav'))
            for f in files:
                self.samples.append((f, idx))
        random.shuffle(self.samples)
        self.sr = sr
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path,label = self.samples[idx]
        y, _ = librosa.load(path, sr=self.sr)
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        if mel_db.shape[1] < 128:
            mel_db = np.pad(mel_db, ((0,0),(0,128-mel_db.shape[1])), mode='constant')
        else:
            mel_db = mel_db[:,:128]
        mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
        return torch.tensor(mel_db).unsqueeze(0).float(), label

class SmallAudioCNN(torch.nn.Module):
    def __init__(self, n_classes=len(LABELS)):
        super().__init__()
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(1,16,3,padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(16,32,3,padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        )
        self.fc = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(32*32*32, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, n_classes)
        )
    def forward(self,x):
        return self.fc(self.conv(x))

def train(data_dir, epochs=20, batch=16):
    ds = AudioDataset(data_dir)
    dl = DataLoader(ds, batch_size=batch, shuffle=True)
    model = SmallAudioCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        total=0
        for x,y in dl:
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"Epoch {epoch+1}/{epochs} loss={total:.4f}")
    os.makedirs('models_store', exist_ok=True)
    torch.save(model.state_dict(), 'models_store/audio_model.pth')
    print('Saved model to models_store/audio_model.pth')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data/audio')
    p.add_argument('--epochs', type=int, default=20)
    args = p.parse_args()
    train(args.data_dir, args.epochs)
