# AI-Enabled Health Monitoring & Safety System for Elderly Autonomous Mobility

## 📌 Project Overview
As autonomous vehicles become a primary mode of transportation for the elderly, ensuring passenger health and safety during transit is critical. This project is a real-time, multimodal physiological monitoring system designed to detect sudden health anomalies (e.g., cardiac events, sudden drops in oxygen) in elderly passengers while they ride. 

This repository contains the core Machine Learning pipeline (the "Brain") of the system, which processes raw medical time-series data, extracts vital features, and trains an unsupervised anomaly detection model.

## 🏗️ System Architecture

### Phase 1: Model Training (Offline)
The current pipeline processes data from the **MIMIC-III Waveform Database** and is structured as follows:
1. **Preprocessing (`src/preprocessing.py`):** Handles missing sensor data and applies a 4th-order Butterworth bandpass filter (0.5Hz - 45Hz) to remove environmental noise like vehicle vibrations and baseline wander.
2. **Feature Extraction (`src/features.py`):** Uses SciPy peak detection to extract dynamic Heart Rate (HR) and Heart Rate Variability (HRV) from ECG data, alongside Perfusion Index proxies (mean/variance) from SpO2 PLETH waveforms.
3. **Model Training (`src/models.py`):** Uses an **Isolation Forest** unsupervised machine learning model to learn the specific resting biological baseline of the passenger.
4. **Execution Pipeline (`main.py`):** Uses an overlapping sliding-window technique to build a robust training matrix from continuous data, applies a Train/Test split, and saves a trained `.pkl` model for live deployment.

### Phase 2: Live Monitoring (Real-Time Deployment)
Real-time inference system that continuously monitors passenger vitals via wearable sensors:
1. **BLE Hardware Integration (`live_monitoring.py`):** Streams ECG data from Polar H10 chest strap and PPG waveforms from Wellue O2Ring via Bluetooth Low Energy (BLE).
2. **Concurrent Data Processing:** Maintains dual 20-second sliding windows (2500 samples @ 125Hz) for ECG and PPG, synchronized for consistent inference timing.
3. **Live Feature Extraction:** Dynamically computes HR, HRV, and perfusion metrics from incoming waveforms in real-time.
4. **Continuous Prediction:** Feeds feature vectors to the trained Isolation Forest model every 20 seconds to detect anomalies and output health status.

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
pip install numpy scipy scikit-learn wfdb matplotlib joblib bleak asyncio
```

## 🚀 Usage

### Train the Model (Offline)
To train the anomaly detection model and test it against real, hidden medical data, run the main pipeline:
```bash
python main.py
```
**Expected Output:**
The script will download continuous physiological data, slide a 20-second window across the waveforms, extract the features, train the Isolation Forest, and output the inference results (Normal vs. Alert) on a hidden test set. The trained model will be saved to *src/anomaly_detector.pkl*.

### Deploy Live Monitoring (Real-Time)
To run the live health monitoring system with connected wearables:
```bash
python live_monitoring.py
```
**Prerequisites:**
- Update `O2_RING_MAC`, `POLAR_H10_MAC`, `O2_RING_NOTIFY_UUID`, and `POLAR_H10_NOTIFY_UUID` with your device addresses
- Pair wearables to your machine via Bluetooth
- Trained model must exist at `src/anomaly_detector.pkl`

**Expected Output:**
Real-time console diagnostics showing:
- Heart Rate (BPM) and Heart Rate Variability (ms)
- PPG waveform statistics
- Anomaly detection status (NORMAL / ALERT)

## 📊 Data Flow

```
Live Wearables (Polar H10 + O2Ring)
        ↓ [BLE Streaming]
Async Callbacks (handle_polar_ecg, handle_o2ring_pleth)
        ↓ [Circular Buffers]
20-Second Windows (2500 samples each)
        ↓ [Signal Processing]
Feature Extraction (HR, HRV, PPG stats)
        ↓ [ML Pipeline]
Isolation Forest Prediction
        ↓
Health Status Output (NORMAL / ALERT)
```

## 🔧 Configuration

Key parameters in `live_monitoring.py`:
- `FS = 125.0` - Sampling frequency (Hz)
- `WINDOW_SIZE = 2500` - Samples per 20-second window
- Device MAC addresses and notification UUIDs (must be configured)

To find your device UUIDs, run:
```bash
python find_uuids.py
```

## 📝 Project Structure

```
MODELTRAINING/
├── src/
│   ├── preprocessing.py      # Signal filtering & cleaning
│   ├── features.py           # HR, HRV, PPG extraction
│   └── models.py             # Isolation Forest training
├── main.py                   # Offline training pipeline
├── live_monitoring.py        # Real-time inference loop
├── find_uuids.py            # BLE device UUID scanner
├── anomaly_detector.pkl      # Trained model (generated)
└── README.md
```
