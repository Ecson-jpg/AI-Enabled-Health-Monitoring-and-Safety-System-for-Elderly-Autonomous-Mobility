import asyncio
import numpy as np
from bleak import BleakClient
from collections import deque
import time

from src.preprocessing import clean_pipeline
from src.features import extract_multimodal_features
from src.models import load_model

# 1. RETRIEVE MAC ADDRESSES
O2_RING_MAC = ""
POLAR_H10_MAC = ""

# Standard BLE Characteristic UUIDs for real-time streaming
O2_RING_NOTIFY_UUID = ""
POLAR_H10_NOTIFY_UUID = ""

# Global streaming buffers to hold real-time data points
# At 125Hz, 20 seconds of continuous data = 2500 samples
FS = 125.0
WINDOW_SIZE = 2500
live_ecg_buffer = deque(maxlen=WINDOW_SIZE)
live_pleth_buffer = deque(maxlen=WINDOW_SIZE)

# 2. BLUETOOTH BYTE UNPACKING HANDLERS
def handle_polar_ecg(sender, data):
    """
    Unpacks raw byte frames into microvolt values.
    """
    global live_ecg_buffer
    # Polar H10 ECG data packet structure:
    # data[0]: Frame Type, data[1-9]: Timestamp data[10]: Sequence number, data[11:]: 3-byte integer ECG values
    if len(data) > 11 and data[0] == 0x00:
        # Step through the frame bytes 3 at a time to parse samples
        for i in range(11, len(data), 3):
            if i + 2 < len(data):
                # Reconstruct signed 24-bit integer from bytes
                sample = int.from_bytes(data[i:i+3], byteorder='little', signed=True)
                live_ecg_buffer.append((time.time(), float(sample)))

def handle_o2ring_pleth(sender, data):
    """
    Extracts the photoplethysmography (PPG) wave amplitude points.
    """
    global live_pleth_buffer
    # Typical Viatom stream packet payload contains 1-second chunks of waves
    if len(data) >= 4 and data[0] == 0x55:
        # Parse out raw pulse/saturation metrics if available in the frame
        # and step through wave point sequences
        for byte_val in data[4:]:
            live_pleth_buffer.append((time.time(), float(byte_val)))

# 3. REAL-TIME MACHINE LEARNING INFERENCE LOOP
async def inference_execution_loop(detector):
    """
    Continuously monitors the streaming shared memory buffers. Once a full 
    20-second sliding window is met on both sensors, it processes and predicts.
    """
    print("\n ML Inference Loop Online. Awaiting sensor sync window...")
    
    while True:
        # Check if both sensor channels have gathered a complete 20-second data frame
        if len(live_ecg_buffer) >= WINDOW_SIZE and len(live_pleth_buffer) >= WINDOW_SIZE:
            
            # Get the most recent 20-second window
            ecg_data = list(live_ecg_buffer)
            pleth_data = list(live_pleth_buffer)
            
            # Extract just the values (drop timestamps for now)
            raw_ecg_window = np.array([val for _, val in ecg_data[-WINDOW_SIZE:]])
            raw_pleth_window = np.array([val for _, val in pleth_data[-WINDOW_SIZE:]])
            
            try:
                # 1. Clean the incoming live hardware streams via filters
                c_ecg, c_pleth = clean_pipeline(raw_ecg_window, raw_pleth_window, fs=FS)
                
                # 2. Extract biometric feature vector from the cleaned wave peaks
                feats = extract_multimodal_features(c_ecg, c_pleth, fs=FS)
                
                # 3. Format into the exact 2D array structure expected by Scikit-Learn
                live_vector = np.array([[
                    feats['hr'], 
                    feats['hrv_rmssd'], 
                    feats['pleth_mean'], 
                    feats['pleth_variance']
                ]])
                
                # 4. Finally using the model for prediction
                prediction = detector.predict(live_vector)
                
                # Output live diagnostics to console
                print("\n================= VEHICLE INFERENCE COGNITION =================")
                print(f"Metrics  -> HR: {round(feats['hr'], 1)} BPM | HRV: {round(feats['hrv_rmssd'], 1)} ms")
                print(f"Waveforms-> PLETH Mean: {round(feats['pleth_mean'], 3)} | Var: {round(feats['pleth_variance'], 5)}")
                
                if prediction[0] == 1:
                    print("STATUS REPORT: [ NORMAL ]")
                else:
                    print("STATUS REPORT: [ ALERT ]")
                print("===============================================================\n")
                
            except Exception as e:
                print(f"Warning: Window processing skip due to signal artifact: {e}")
                
        # Sleep briefly to give CPU execution cycles back to BLE collection threads
        await asyncio.sleep(0.5)

# 4. MAIN ASYNCHRONOUS DEVICE INITIALIZATION
async def main():
    # Load pre-trained model
    try:
        detector = load_model('src/anomaly_detector.pkl')
        print("Model successfully loaded from disk.")
    except FileNotFoundError:
        print("Model file not found.")
        return

    print("\nConnecting to hardware peripherals...")
    print(f" -> Target 1 (O2Ring): {O2_RING_MAC}")
    print(f" -> Target 2 (H10 Strap): {POLAR_H10_MAC}")

    # Establish connections to both BLE clients concurrently
    async with BleakClient(O2_RING_MAC) as o2_client, BleakClient(POLAR_H10_MAC) as polar_client:
        print("\nConnected to both devices. Activating notification profiles...")
        
        # Subscribe to notification channels on both physical servers
        await o2_client.start_notify(O2_RING_NOTIFY_UUID, handle_o2ring_pleth)
        await polar_client.start_notify(POLAR_H10_NOTIFY_UUID, handle_polar_ecg)
        
        # Concurrently boot our inference processing routine alongside the Bluetooth receivers
        await inference_execution_loop(detector)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nStopping Live Monitor. Safety System Offline.")