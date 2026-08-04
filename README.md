# 🌾 Sustainable Wildlife Movement Detection and Crop Protection System

## AI + IoT Based Smart Agriculture Solution using YOLOv8, Deep Learning, and Django

---

## 📌 Project Overview

The **Sustainable Wildlife Movement Detection and Crop Protection System** is an AI and IoT-based smart farming solution developed to reduce crop damage caused by wild animals while maintaining ecological balance.

The system uses **Artificial Intelligence, Computer Vision, Audio Processing, and IoT integration** to identify wildlife movement near agricultural fields and provide early alerts to farmers.

When an animal is detected through the camera or audio monitoring system, the AI model analyzes the input, updates the monitoring dashboard, sends alerts to farmers, and supports automated deterrent activation to safely prevent crop damage.

The main objective of this project is to create a **non-harmful, sustainable, and intelligent crop protection system** that reduces human-animal conflict.

---

# 🎯 Objectives

- Detect wildlife movement using AI-based image recognition.
- Identify animal sounds using deep learning audio classification.
- Provide real-time monitoring through a web dashboard.
- Alert farmers immediately during animal intrusion.
- Support IoT-based automated deterrent systems.
- Reduce crop loss using an eco-friendly approach.
- Promote sustainable agriculture and wildlife conservation.

---

# ✨ Key Features

## 🦌 AI-Based Animal Detection

- Wildlife detection using YOLOv8 object detection model.
- Identifies animals from captured images.
- Provides prediction results with confidence scores.
- Supports real-time image analysis.

---

## 🎤 Animal Sound Classification

- Deep learning-based audio classification.
- Uses audio preprocessing and feature extraction.
- Classifies animal sounds using a trained TensorFlow model.
- Helps in wildlife monitoring through sound analysis.

---

## 📷 Smart Camera Monitoring

- Camera-based monitoring for animal movement.
- Captures images when suspicious activity occurs.
- Sends captured data to the AI detection system.

---

## 🚨 Alert Notification System

When an animal is detected:

- Detection information is recorded.
- Farmer can receive alerts.
- Helps in taking quick preventive action.

---

## 🔊 IoT-Based Crop Protection

The system can be integrated with IoT devices such as:

- ESP32 Camera Module
- Buzzer/Speaker
- Warning systems
- Automated deterrent devices

The purpose is to safely discourage animals without harming wildlife.

---

# 🏗 System Architecture

```
                 Camera / IoT Sensor
                         |
                         |
                         ▼
              Wildlife Movement Detection
                         |
                         ▼
                Image / Audio Input
                         |
              -------------------------
              |                       |
              ▼                       ▼
          YOLOv8 Model        Audio CNN Model
              |                       |
              ----------- ------------
                         |
                         ▼
                 AI Prediction Result
                         |
                         ▼
              Django Web Dashboard
                         |
        --------------------------------
        |              |               |
        ▼              ▼               ▼
   Farmer Alert   Detection Logs   IoT Control
                                      |
                                      ▼
                              Deterrent System
```

---

# 🛠 Technologies Used

## Programming Language

- Python

## Artificial Intelligence

- YOLOv8
- TensorFlow
- Keras
- Deep Learning
- Machine Learning

## Computer Vision

- OpenCV
- Ultralytics YOLO

## Audio Processing

- Librosa
- Mel Spectrogram
- CNN Classification

## Web Development

- Django
- HTML
- CSS
- JavaScript

## Database

- SQLite

## Version Control

- Git
- GitHub

## IoT Integration

- ESP32-CAM
- Sensors
- Alert and deterrent devices

---

# 📂 Project Structure

```
FarmGuard_AI_Dashboard/

│
├── core/
│   ├── services/
│   │   ├── yolo_service.py
│   │   ├── audio_service.py
│   │   └── behavior_service.py
│   │
│   ├── templates/
│   ├── static/
│   └── views.py
│
├── farmguard/
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── models/
│   └── animal_sound_classifier.h5
│
├── models_store/
│   └── yolo_best.pt
│
├── scripts/
│   ├── train_audio.py
│   ├── train_audio_model.py
│   ├── process_video.py
│   └── preprocessing scripts
│
├── demo/
│   └── project_demo.mp4
│
├── manage.py
├── requirements.txt
└── README.md
```

---

# 🧠 AI Model Details

## YOLOv8 Object Detection

Purpose:
- Detect animals from images.
- Identify wildlife intrusion.
- Provide confidence-based predictions.

Model:
- YOLOv8 custom trained model.

---

## Audio Classification Model

Purpose:
- Recognize animal sounds.
- Support wildlife identification through audio.

Technology:
- TensorFlow/Keras CNN Model.
- Audio feature extraction using Mel Spectrogram.

---

# ⚙️ Installation and Setup

## 1. Clone Repository

```bash
git clone https://github.com/Thaiba786/FarmGuard_AI_Dashboard.git
```

## 2. Navigate to Project Folder

```bash
cd FarmGuard_AI_Dashboard
```

## 3. Create Virtual Environment

```bash
python -m venv venv
```

## 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

## 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 6. Run Database Migration

```bash
python manage.py migrate
```

## 7. Start Application

```bash
python manage.py runserver
```

Open:

```
http://127.0.0.1:8000/
```

---

# 🎥 Project Demonstration

Complete working demonstration of the project:

▶️ **Project Demo Video**

```
demo/project_demo.mp4
```

---

# 🌱 Sustainability Impact

This project contributes towards sustainable agriculture by:

- Reducing crop losses caused by wildlife.
- Preventing harmful wildlife control methods.
- Supporting peaceful human-animal coexistence.
- Improving smart farming practices.
- Encouraging environmentally friendly solutions.

---

# 📊 Applications

- Smart farming
- Wildlife monitoring
- Agricultural protection
- Forest boundary monitoring
- Human-animal conflict prevention

---

# 🔮 Future Enhancements

- Real-time CCTV integration.
- Mobile application development.
- GPS-based animal tracking.
- Cloud-based monitoring.
- SMS and WhatsApp alerts.
- Solar-powered IoT deployment.
- Multiple camera support.
- Edge AI implementation.

---

# 💡 Skills Demonstrated

Through this project, I gained practical experience in:

- Artificial Intelligence
- Deep Learning
- Computer Vision
- Audio Signal Processing
- IoT Integration
- Django Web Development
- Model Deployment
- Database Management
- Git and GitHub

---

# 👩‍💻 Developer

**Thaiba Kasim**

Bachelor of Information Technology

GitHub:

https://github.com/Thaiba786

---

# 📄 License

This project is developed for educational and research purposes focusing on sustainable agriculture and wildlife protection.

---

⭐ If you find this project interesting, consider giving it a star.
