<div align="center">

  <img src="Visign_logo.png" alt="Visign Logo" width="220" />

  # Visign: Real-Time Sign Language Recognition & Translation (ASL)

  [![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
  [![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
  [![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Tracking-teal.svg?style=flat-square)](https://google.github.io/mediapipe/)
  [![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
  [![PyQt5](https://img.shields.io/badge/PyQt5-GUI%20Framework-brightgreen.svg?style=flat-square&logo=qt&logoColor=white)](https://www.riverbankcomputing.com/software/pyqt/)

  **A modern computer vision desktop application that translates American Sign Language (ASL) gestures into text and speech in real-time.**

</div>

---

## 📌 Project Overview

**Visign** is an AI-powered desktop application designed to translate American Sign Language (ASL) hand gestures into real-time text and speech. Using live webcam input, Visign extracts 21 3D hand landmarks via **Google MediaPipe**, classifies gestures using a trained **Random Forest Machine Learning Model**, displays predictions on a sleek **PyQt5 GUI**, and provides **Text-to-Speech (TTS)** audio output.

---

## ✨ Key Features

* **🎥 Real-Time ASL Gesture Recognition:** High-frame-rate landmark tracking and instant sign prediction (A-Z alphabet).
* **🔊 Text-to-Speech (TTS) Integration:** Converts recognized sign text into audible speech using `pyttsx3`.
* **📊 Model Metrics & Visualizations:** Includes pre-calculated confusion matrix (`confusion_matrix.png`) and dataset distribution chart (`data_distribution.png`).
* **🖥️ User-Friendly PyQt5 Interface:** Intuitive desktop GUI featuring live camera feedback and prediction history.
* **🛠️ Modular Dataset Tools:** Includes scripts to record new gesture samples, extend datasets, and retrain models easily.

---

## ⚙️ Technical Architecture & Pipeline

```
[ Webcam Live Input ] ──► [ OpenCV Frame Capture ]
                                 │
                                 ▼
                     [ MediaPipe Hand Landmark Tracking ]
                                 │ (Extracts 21 (x, y) keypoints per hand)
                                 ▼
                     [ Random Forest Classifier (model.p) ]
                                 │ (Predicts Gesture & Confidence %)
                                 ▼
                     [ PyQt5 Desktop Interface & pyttsx3 TTS ]
```

---

## 📊 Model Performance

| Metric | Value |
| :--- | :--- |
| **Accuracy** | **99.37%** |
| **Model Type** | Random Forest Classifier |
| **Supported Gestures** | ASL Alphabet (A–Z) |
| **Feature Extraction** | MediaPipe 21 Hand Keypoint Coordinates |

---

## 📂 Repository Structure

```gcode
Visign/
├── app.py                  # Main PyQt5 GUI Application with real-time translation & TTS
├── train_model.py          # Machine learning model training script (Random Forest)
├── create_dataset.py       # Extracts MediaPipe landmarks from raw images into data.pickle
├── collect_data.py         # OpenCV script to record new sign images via webcam
├── add_data.py             # Appends new sign data samples to existing dataset
├── count_data.py           # Analyzes class distribution and generates distribution graph
├── delete_data.py          # Utility script to clean/remove specific entries from dataset
├── model.p                 # Pre-trained machine learning model weights
├── data.pickle             # Pre-processed landmark dataset (Included in repo)
├── requirements.txt        # Python dependency list
├── Visign_logo.png         # Project logo
└── README.md               # Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

Ensure you have **Python 3.9+** installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/Visign.git
cd Visign
```

### 2. Create a Virtual Environment (Optional but Recommended)
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python app.py
```

---

## 🛠️ Data Collection & Model Retraining Workflow

> **Note:** You do **not** need raw images or external dataset downloads to run or test the app. The repository already contains the pre-processed landmark dataset (`data.pickle`) and trained model (`model.p`).

If you wish to train the model with new custom signs or extend the dataset:

1. **Collect New Samples:** Run `python collect_data.py` to record new images via webcam.
2. **Extract Keypoints:** Run `python create_dataset.py` (or `python add_data.py`) to update `data.pickle`.
3. **Retrain Model:** Run `python train_model.py` to generate a fresh `model.p` classifier.
4. **Analyze Dataset:** Run `python count_data.py` to inspect updated class counts.

---

## 🤝 License & Terms of Use

This project is not licensed under any open-source license.

The source code and documentation are provided for **portfolio, evaluation, and review purposes only**. Evaluators may clone and test the application locally for assessment. You may not copy, modify, redistribute, sublicense, or build commercial products from any part of this repository without prior written permission.

All rights reserved.

