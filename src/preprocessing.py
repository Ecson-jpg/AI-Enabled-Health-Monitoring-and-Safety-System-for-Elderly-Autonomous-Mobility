import numpy as np
import scipy.signal as signal
from sklearn.preprocessing import MinMaxScaler

def handle_missing_data(signal_array):
    if np.isnan(signal_array).any():
        return np.nan_to_num(signal_array, nan=np.nanmean(signal_array))
    return signal_array

def apply_bandpass_filter(signal_array, fs=125.0, lowcut=0.5, highcut=45.0, order=4):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, signal_array)

def normalize_signal(signal_array):
    scaler = MinMaxScaler(feature_range=(0, 1))
    return scaler.fit_transform(signal_array.reshape(-1, 1)).flatten()

def clean_pipeline(raw_ecg, raw_pleth, fs):
    """Orchestrates the entire cleaning step for a single window of data"""
    # 1. Handle missing data
    ecg_filled = handle_missing_data(raw_ecg)
    pleth_filled = handle_missing_data(raw_pleth)
    
    # 2. Filter ECG
    ecg_filtered = apply_bandpass_filter(ecg_filled, fs=fs)
    
    # 3. Normalize both
    return normalize_signal(ecg_filtered), normalize_signal(pleth_filled)