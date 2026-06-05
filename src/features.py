import numpy as np
import scipy.signal as signal

def extract_ecg_features(clean_ecg, fs=125.0):
    # Find R-Peaks 
    peaks, _ = signal.find_peaks(clean_ecg, prominence=0.3, distance=50)
    
    # if the signal is inverted, flip it and try again
    if len(peaks) < 2:
        inverted_ecg = -clean_ecg
        # Normalize the inverted signal back to 0-1 range
        inverted_ecg = (inverted_ecg - inverted_ecg.min()) / (inverted_ecg.max() - inverted_ecg.min())
        peaks, _ = signal.find_peaks(inverted_ecg, prominence=0.3, distance=50)

    if len(peaks) < 2:
        return {"hr": 0.0, "hrv_rmssd": 0.0}
    
    # Calculate RR intervals in seconds
    rr_intervals = np.diff(peaks) / fs

    # Calculate HR
    mean_rr = np.mean(rr_intervals)
    hr = 60 / mean_rr

    # Calculate HRV ( rmssd = root mean square of successive differences)
    rr_diffs = np.diff(rr_intervals)
    hrv_rmssd = np.sqrt(np.mean(rr_diffs ** 2)) * 1000 # convert to Miliseconds

    return{
        "hr": round(hr, 2),
        "hrv_rmssd": round(hrv_rmssd, 2),
        "num_peaks": len(peaks)
    }

def extract_pleth_features(norm_pleth):
    pleth_var = np.var(norm_pleth)
    pleth_mean = np.mean(norm_pleth)

    return {
        "pleth_mean": round(float(pleth_mean), 4),
        "pleth_variance": round(float(pleth_var), 4)
    }

def extract_multimodal_features(clean_ecg, norm_pleth, fs=125.0):
    ecg_feats = extract_ecg_features(clean_ecg, fs)
    pleth_feats = extract_pleth_features(norm_pleth)

    # merge everything into a dictionary
    combined = {**ecg_feats, **pleth_feats}

    return combined