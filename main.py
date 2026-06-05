import wfdb
from src.preprocessing import clean_pipeline
from src.features import extract_multimodal_features

# 1. Fetch data
record = wfdb.rdrecord('3000063_0013', sampfrom=0, sampto=1250, pn_dir='mimic3wdb/1.0/30/3000063/')
raw_ecg = record.p_signal[:, 0]
raw_pleth = record.p_signal[:, 2]

# 2. Clean data
clean_ecg, clean_pleth = clean_pipeline(raw_ecg, raw_pleth, fs=record.fs)

print("Data successfully run through modular preprocessing pipeline!")

# 3. Extraction
features = extract_multimodal_features(clean_ecg, clean_pleth, fs=record.fs)

print("\n--- EXTRACTED FEATURE VECTOR FOR MODEL INPUT ---")
for key, value in features.items():
    print(f"{key}: {value}")