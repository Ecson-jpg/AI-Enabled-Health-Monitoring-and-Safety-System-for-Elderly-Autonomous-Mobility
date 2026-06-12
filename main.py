import numpy as np
import wfdb
from src.preprocessing import clean_pipeline
from src.features import extract_multimodal_features
from src.models import train_anomaly_detector, save_model

print("Downloading continuous MIMIC data...")
# Fetch 10 minutes of continuous data
long_record = wfdb.rdrecord('3000063_0013', sampfrom=0, sampto=111125, pn_dir='mimic3wdb/1.0/30/3000063/')
full_ecg = long_record.p_signal[:, 0]
full_pleth = long_record.p_signal[:, 2]

window_size = 2500 # 20 seconds per window
step_size = 125
real_training_data = []

print("Running extraction...")
# The Loop: Cleaning and Extracting features
for i in range(0, len(full_ecg) - window_size, step_size):
    window_ecg = full_ecg[i : i + window_size]
    window_pleth = full_pleth[i : i + window_size]
    
    # Clean and extract inside the loop
    c_ecg, c_pleth = clean_pipeline(window_ecg, window_pleth, fs=125.0)
    feats = extract_multimodal_features(c_ecg, c_pleth, fs=125.0)
    
    if feats['hr'] > 0:
        real_training_data.append([
            feats['hr'], 
            feats['hrv_rmssd'], 
            feats['pleth_mean'], 
            feats['pleth_variance']
        ])

# BEgin Training
training_matrix = np.array(real_training_data)
print(f"Successfully extracted {len(training_matrix)} total real samples from MIMIC!")

# SPLIT DATA INTO TRAIN AND TEST SETS
# Take 90% for training, save the remaining 10% for testing
split_idx = int(len(training_matrix) * 0.9)
X_train = training_matrix[:split_idx]
X_test = training_matrix[split_idx:]

print(f"Using {len(X_train)} samples for training.")
print(f"Reserving {len(X_test)} real samples for testing.")

# 1. Train the model ONLY on the training subset
print("\nTraining Isolation Forest anomaly detector...")
detector = train_anomaly_detector(X_train, contamination=0.05)
save_model(detector, 'src/anomaly_detector.pkl')

# TEST THE MODEL ON REAL HIDDEN SAMPLES
print("\n--- INFERENCE RESULTS ON REAL TEST SAMPLES ---")

for idx, real_sample in enumerate(X_test[:5]):
    # Reshape the single 1D row into a 2D array for scikit-learn
    live_features = real_sample.reshape(1, -1)
    
    # Run prediction (1 = Normal, -1 = Anomaly)
    prediction = detector.predict(live_features)
    
    hr_val = round(real_sample[0], 2)
    hrv_val = round(real_sample[1], 2)
    pleth_mean = round(real_sample[2], 4)
    pleth_var = round(real_sample[3], 5)
    
    if prediction[0] == 1:
        print(f"Sample #{idx+1} [HR: {hr_val} | HRV: {hrv_val} | PL_Mean: {pleth_mean} | PL_Var: {pleth_var}] -> Status: [ NORMAL ]")
    else:
        print(f"Sample #{idx+1} [HR: {hr_val} | HRV: {hrv_val} | PL_Mean: {pleth_mean} | PL_Var: {pleth_var}] -> Status: [ ALERT ]")