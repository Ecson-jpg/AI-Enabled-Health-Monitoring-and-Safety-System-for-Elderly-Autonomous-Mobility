# AI-Enabled Health Monitoring & Safety System for Elderly Autonomous Mobility

## 📌 Project Overview
As autonomous vehicles become a primary mode of transportation for the elderly, ensuring passenger health and safety during transit is critical. This project is a real-time, multimodal physiological monitoring system designed to detect sudden health anomalies (e.g., cardiac events, sudden drops in oxygen) in elderly passengers while they ride. 

This repository contains the core Machine Learning pipeline (the "Brain") of the system, which processes raw medical time-series data, extracts vital features, and trains an unsupervised anomaly detection model.

## 🏗️ System Architecture

The current pipeline processes data from the **MIMIC-III Waveform Database** and is structured as follows:
1. **Preprocessing (`src/preprocessing.py`):** Handles missing sensor data and applies a 4th-order Butterworth bandpass filter (0.5Hz - 45Hz) to remove environmental noise like vehicle vibrations and baseline wander.
2. **Feature Extraction (`src/features.py`):** Uses SciPy peak detection to extract dynamic Heart Rate (HR) and Heart Rate Variability (HRV) from ECG data, alongside Perfusion Index proxies (mean/variance) from SpO2 PLETH waveforms.
3. **Model Training (`src/models.py`):** Uses an **Isolation Forest** unsupervised machine learning model to learn the specific resting biological baseline of the passenger.
4. **Execution Pipeline (`main.py`):** Uses an overlapping sliding-window technique to build a robust training matrix from continuous data, applies a Train/Test split, and saves a trained `.pkl` model for live deployment.

## ⚙️ Installation & Setup

To run this project locally, you need Python installed and a virtual environment set up.

**1. Clone the repository**
```bash
git clone [https://github.com/Ecson-jpg/AI-Enabled-Health-Monitoring-and-Safety-System-for-Elderly-Autonomous-Mobility.git](https://github.com/Ecson-jpg/AI-Enabled-Health-Monitoring-and-Safety-System-for-Elderly-Autonomous-Mobility.git)
cd AI-Enabled-Health-Monitoring-and-Safety-System-for-Elderly-Autonomous-Mobility
```
**2. Create and activate a virtual environment**
- Mac/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
- Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```
**3. Intall dependencies**
```bash
pip install numpy scipy scikit-learn wfdb matplotlib joblib
```

## 🚀 Usage

To train the anomaly detection model and test it against real, hidden medical data, run the main pipeline:
```bash
python main.py
```
**Expected Output:**
The script will download continuous physiological data, slide a 20-second window across the waveforms, extract the features, train the Isolation Forest, and output the inference results (Normal vs. Alert) on a hidden test set. The trained model will be saved to *src/anomaly_detector.pkl*.