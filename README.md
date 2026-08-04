
# FarmGuard AI Dashboard (Django + YOLO + Audio)
This is a complete project skeleton for a Django-based dashboard that integrates:
- Webcam image detection (YOLOv8 / Ultralytics)
- Audio detection (record from microphone → classify animal sounds)
- MongoDB logging (use MongoDB Compass to view data)
- Farmer-friendly dashboard UI with agriculture theme and animations
- Training scripts & instructions for YOLO (images) and audio classifier (mel-CNN)

**Important**: This repository is a skeleton. You will need to install dependencies, download/train models, and provide datasets. Follow the Windows 11 instructions below to get running.

---

## Quick start (Windows 11) — extract and run in VS Code
1. Extract the ZIP you downloaded from this workspace to a folder, e.g. `C:\Projects\FarmGuard_AI_Dashboard`.
2. Open the folder in **VS Code**.
3. Install Python 3.10+ and ensure `python` is on your PATH. (Verify: `python --version`)
4. Install **ffmpeg** (required for audio conversion):
   - Download from https://ffmpeg.org/download.html (or use a prebuilt Windows binary).
   - Add the `ffmpeg/bin` folder to your PATH environment variable.
5. Start MongoDB (if using local): ensure `mongod` is running (or use MongoDB Atlas — update `MONGO_URI` in `.env`).
6. Create and activate a virtual environment in the project root:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
7. Copy `.env.example` to `.env` and edit if needed (set `MONGO_URI`, `DJANGO_SECRET_KEY`, `DEBUG`).
8. Run Django migrations and create a superuser:
   ```powershell
   python manage.py migrate
   python manage.py createsuperuser
   ```
9. Run the server:
   ```powershell
   python manage.py runserver
   ```
10. Open `http://127.0.0.1:8000/` in Chrome or Edge (for camera/microphone permissions use `localhost` or `127.0.0.1`).

---
## What is included in this ZIP (skeleton)
- `manage.py`, `farmguard/` (Django settings & URLs)
- `core/` app with views, services, templates and static assets
- `models_store/` (place trained weights here: `yolo_best.pt`, `audio_model.pth`)
- `data/` (dataset placeholders)
- `scripts/train_audio.py` (simple audio training example)
- `scripts/train_yolo_instructions.txt` (how to prepare YOLO data.yaml and train with Ultralytics)
- `requirements.txt` listing pip packages needed
- `.env.example` for configuration

---
## How to train YOLOv8 locally (high-level)
1. Prepare dataset in YOLO format (images + labels). Structure:
   ```
   data/
     images/
       train/
       val/
     labels/
       train/
       val/
   ```
2. Create `data.yaml` with `names:` list of classes and `train:` / `val:` paths.
3. Install ultralytics and torch (use the correct torch command for your GPU from https://pytorch.org/). Example CPU fallback:
   ```powershell
   pip install ultralytics
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   ```
4. Train:
   ```powershell
   yolo task=detect mode=train model=yolov8n.pt data=./data/data.yaml epochs=50 imgsz=640
   ```
5. Copy the resulting `best.pt` to `models_store/yolo_best.pt`.

See `scripts/train_yolo_instructions.txt` for more details and tips (use Roboflow/LabelImg).

---
## How to train the audio classifier (high-level)
- Collect WAV clips per class (2–5s preferred) and place under `data/audio/<label>/*.wav`.
- Run `python scripts/train_audio.py --data_dir data/audio --epochs 30` to train a small mel-spectrogram CNN. The model will be saved to `models_store/audio_model.pth`.
- The dashboard will use `models_store/audio_model.pth` for predictions.

---
## Notes & gotchas
- YOLO training is GPU-intensive. If you don't have a GPU, use Google Colab and download weights.
- Browser audio recording uses `MediaRecorder`; browsers often record WAV/WEBM; ffmpeg is required to convert non-wav formats on the backend.
- `getUserMedia` requires HTTPS or `localhost`.
- This skeleton uses `pymongo` for logging to MongoDB; user accounts are managed by Django default DB.

---
If you want, after testing the skeleton I can:
- Provide a Colab notebook that trains YOLO on your uploaded dataset.
- Add more UI polish or React/Tailwind version.
