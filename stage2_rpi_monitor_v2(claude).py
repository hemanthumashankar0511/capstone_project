import json
import time
import math
import serial
import numpy as np
import pywt
import neurokit2 as nk
import tensorflow as tf

# ==============================
# CONFIG
# ==============================
SERIAL_PORT = "/dev/ttyUSB0"
BAUD_RATE = 115200

TFLITE_MODEL_PATH = "models/arrhythmia_model.tflite"

# ECG sampling rate (MUST match training!)
ECG_SAMPLING_RATE = 360  # Hz

# Arrhythmia classes (MUST match training order!)
ARRHYTHMIA_CLASSES = [
    "Normal (N)",
    "Supraventricular (S)", 
    "Ventricular (V)",
    "Fusion (F)",
    "Unknown (Q)",
]

# ==============================
# Thresholds for alerts
# ==============================
TEMP_FEVER = 37.8
TEMP_HIGH_FEVER = 39.0
TEMP_HYPOTHERMIA = 35.0

SPO2_MILD_LOW = 94
SPO2_CRITICAL_LOW = 90

ACC_FREEFALL_G = 0.6
ACC_IMPACT_G = 3.0

# Alert durations
FEVER_DURATION = 45
HYPO_DURATION = 90
SPO2_MILD_DURATION = 20
SPO2_CRIT_DURATION = 10

# Arrhythmia alerting
ARR_CONF_THRESHOLD = 0.75
ARR_MAX_BEATS_PRINT = 5


# ==============================
# ECG Preprocessing (MATCH TRAINING!)
# ==============================
def denoise_ecg(ecg_signal: np.ndarray) -> np.ndarray:
    """
    Wavelet denoising using sym4 - EXACTLY as in training
    """
    if len(ecg_signal) == 0:
        return ecg_signal
    
    # Use sym4 wavelet
    w = pywt.Wavelet('sym4')
    maxlev = pywt.dwt_max_level(len(ecg_signal), w.dec_len)
    maxlev = max(1, min(maxlev, 6))
    
    coeffs = pywt.wavedec(ecg_signal, 'sym4', level=maxlev)
    
    # Adaptive thresholding
    threshold = 0.04
    for i in range(1, len(coeffs)):
        if coeffs[i].size > 0:
            coeffs[i] = pywt.threshold(coeffs[i], threshold * max(coeffs[i]))
    
    rec = pywt.waverec(coeffs, 'sym4')
    return rec[:len(ecg_signal)]


def preprocess_ecg_for_model(raw_ecg_samples):
    """
    Complete preprocessing pipeline matching training
    
    Input: List of integers [0-4095] from ADC
    Output: Numpy array normalized for model
    """
    # Convert to numpy
    ecg = np.array(raw_ecg_samples, dtype=np.float32)
    
    # Step 1: Convert ADC to voltage-like range
    # Assuming 12-bit ADC (0-4095) with 0V at midpoint
    ecg = ecg.astype(np.float32)
    
    # Step 2: Denoise with wavelet
    ecg_denoised = denoise_ecg(ecg)
    
    # Step 3: Z-score normalization (CRITICAL - match training!)
    mean = np.mean(ecg_denoised)
    std = np.std(ecg_denoised)
    
    if std < 1e-6:
        # Flat signal - return zeros
        return np.zeros_like(ecg_denoised)
    
    ecg_normalized = (ecg_denoised - mean) / std
    
    return ecg_normalized


# ==============================
# TFLite Model Wrapper
# ==============================
class ArrhythmiaTFLiteModel:
    def __init__(self, model_path: str):
        print(f"Loading TFLite model from {model_path}...")
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Get expected input shape
        in_shape = self.input_details[0]["shape"]
        self.expected_len = int(in_shape[1])  # Should be 360
        
        print(f"Model input shape: {in_shape}")
        print(f"Model expects ECG segments of length: {self.expected_len}")
        print(f"Input dtype: {self.input_details[0]['dtype']}")
        print(f"Output shape: {self.output_details[0]['shape']}")
        
    def predict_beat(self, beat_segment: np.ndarray):
        """
        Predict arrhythmia class for a single beat
        
        Input: beat_segment - 1D array of length 360, already normalized
        Returns: (class_index, confidence)
        """
        if len(beat_segment) != self.expected_len:
            raise ValueError(f"Expected {self.expected_len} samples, got {len(beat_segment)}")
        
        # Reshape to (1, 360, 1) for Conv1D input
        model_input = beat_segment.astype(np.float32).reshape(1, self.expected_len, 1)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]["index"], model_input)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])
        
        # Get prediction
        probs = output[0]
        class_idx = int(np.argmax(probs))
        confidence = float(probs[class_idx])
        
        return class_idx, confidence


# ==============================
# Alert Timers
# ==============================
class TimedAlert:
    def __init__(self, duration_s: float):
        self.duration_s = duration_s
        self.start_time = None
        self.already_alerted = False
    
    def update(self, condition: bool) -> bool:
        """Returns True when alert should be fired"""
        now = time.time()
        if condition:
            if self.start_time is None:
                self.start_time = now
            if (not self.already_alerted) and (now - self.start_time >= self.duration_s):
                self.already_alerted = True
                return True
        else:
            self.start_time = None
            self.already_alerted = False
        return False


# Create alert instances
temp_fever_alert = TimedAlert(FEVER_DURATION)
temp_high_fever_alert = TimedAlert(30)
temp_hypo_alert = TimedAlert(HYPO_DURATION)
spo2_mild_alert = TimedAlert(SPO2_MILD_DURATION)
spo2_crit_alert = TimedAlert(SPO2_CRIT_DURATION)


# ==============================
# Fall Detection
# ==============================
def compute_fall_status(accel_dict, gyro_dict):
    """Simple fall detection heuristic"""
    ax = accel_dict.get("x", 0.0)
    ay = accel_dict.get("y", 0.0)
    az = accel_dict.get("z", 0.0)
    gx = gyro_dict.get("x", 0.0)
    gy = gyro_dict.get("y", 0.0)
    gz = gyro_dict.get("z", 0.0)
    
    # Acceleration magnitude in g
    g_mag = math.sqrt(ax**2 + ay**2 + az**2) / 9.81
    gyro_mag = math.sqrt(gx**2 + gy**2 + gz**2)
    
    status = "NORMAL"
    if g_mag < ACC_FREEFALL_G:
        status = "POSSIBLE_FREEFALL"
    elif g_mag > ACC_IMPACT_G:
        status = "IMPACT"
    
    return status, g_mag, gyro_mag


# ==============================
# ECG Arrhythmia Processing
# ==============================
def process_ecg_chunk(raw_ecg_samples, model: ArrhythmiaTFLiteModel):
    """
    Process ECG chunk and detect arrhythmias
    
    Input: raw_ecg_samples - List of ADC values (0-4095)
    Returns: List of detection dicts
    """
    if not raw_ecg_samples or len(raw_ecg_samples) < model.expected_len:
        return []
    
    # Preprocess ECG (denoise + normalize)
    ecg_normalized = preprocess_ecg_for_model(raw_ecg_samples)
    
    # Detect R-peaks
    try:
        _, rpeaks = nk.ecg_peaks(ecg_normalized, sampling_rate=ECG_SAMPLING_RATE)
        r_indices = rpeaks["ECG_R_Peaks"]
    except Exception as e:
        print(f"R-peak detection failed: {e}")
        return []
    
    if len(r_indices) == 0:
        return []
    
    detections = []
    
    # Extract beat around each R-peak
    # Model expects 360 samples (180 before + 180 after R-peak)
    half_window = model.expected_len // 2  # 180 samples
    
    for r_idx in r_indices:
        left = r_idx - half_window
        right = r_idx + half_window
        
        # Check bounds
        if left < 0 or right > len(ecg_normalized):
            continue
        
        # Extract beat segment
        beat_segment = ecg_normalized[left:right]
        
        # Verify length (should be exactly 360)
        if len(beat_segment) != model.expected_len:
            continue
        
        # Predict arrhythmia class
        try:
            class_idx, confidence = model.predict_beat(beat_segment)
            class_name = ARRHYTHMIA_CLASSES[class_idx]
            
            detections.append({
                "r_index": int(r_idx),
                "timestamp_sample": int(r_idx),  # Sample number in chunk
                "class_index": class_idx,
                "class_name": class_name,
                "confidence": confidence,
            })
        except Exception as e:
            print(f"Prediction failed for beat at R={r_idx}: {e}")
            continue
    
    return detections


# ==============================
# Main Loop
# ==============================
def main():
    print("="*70)
    print("CLINICAL-GRADE ARRHYTHMIA MONITORING SYSTEM")
    print("="*70)
    
    # Load model
    arr_model = ArrhythmiaTFLiteModel(TFLITE_MODEL_PATH)
    
    # Open serial
    print(f"\nOpening serial port {SERIAL_PORT} at {BAUD_RATE}...")
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    print("✓ Serial connected\n")
    
    last_ecg_ts = None
    
    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            
            if not line:
                continue
            
            # Filter non-JSON lines
            if not (line.startswith("{") and line.endswith("}")):
                continue
            
            # Parse JSON
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"JSON parse error: {line}")
                continue
            
            # Extract data
            timestamp_ms = data.get("timestamp")
            spo2 = data.get("spo2", -1)
            temperature = data.get("temperature")
            accel = data.get("accelerometer", {})
            gyro = data.get("gyroscope", {})
            ecg_info = data.get("ecg", {})
            ecg_samples = data.get("ecg_samples", [])
            
            # ========== Process ECG & Arrhythmia ==========
            arr_detections = []
            if ecg_samples:
                arr_detections = process_ecg_chunk(ecg_samples, arr_model)
            
            # ========== Temperature Alerts ==========
            if temperature is not None and temperature > -100:
                if temp_high_fever_alert.update(temperature >= TEMP_HIGH_FEVER):
                    print(f"\n🚨 ALERT: HIGH FEVER (T = {temperature:.2f}°C) 🚨\n")
                elif temp_fever_alert.update(temperature >= TEMP_FEVER):
                    print(f"\n⚠️  ALERT: Fever (T = {temperature:.2f}°C)\n")
                
                if temp_hypo_alert.update(temperature <= TEMP_HYPOTHERMIA):
                    print(f"\n🚨 ALERT: HYPOTHERMIA (T = {temperature:.2f}°C) 🚨\n")
            
            # ========== SpO2 Alerts ==========
            if spo2 is not None and spo2 > 0:
                if spo2_crit_alert.update(spo2 <= SPO2_CRITICAL_LOW):
                    print(f"\n🚨 ALERT: CRITICAL LOW SpO2 ({spo2}%) 🚨\n")
                elif spo2_mild_alert.update(spo2 < SPO2_MILD_LOW):
                    print(f"\n⚠️  ALERT: Low SpO2 ({spo2}%)\n")
            
            # ========== Fall Detection ==========
            fall_status, g_mag, gyro_mag = None, None, None
            if accel and gyro:
                fall_status, g_mag, gyro_mag = compute_fall_status(accel, gyro)
                if fall_status != "NORMAL":
                    print(f"\n⚠️  FALL ALERT: {fall_status} (|g|={g_mag:.2f}g)\n")
            
            # ========== Print Status ==========
            print("\n" + "="*70)
            print(f"Time: {timestamp_ms} ms")
            
            if temperature is not None:
                print(f"Temperature: {temperature:.2f}°C")
            
            print(f"SpO2: {spo2}%" if spo2 and spo2 > 0 else "SpO2: N/A")
            
            if accel:
                print(f"Accel: x={accel.get('x',0):.3f}, y={accel.get('y',0):.3f}, z={accel.get('z',0):.3f} m/s²")
            
            if fall_status:
                print(f"Fall Status: {fall_status} (|g|={g_mag:.2f}g)")
            
            # ECG info
            if ecg_samples:
                print(f"ECG: {len(ecg_samples)} samples collected")
                
                # Estimate actual sampling rate
                if timestamp_ms and last_ecg_ts:
                    dt = (timestamp_ms - last_ecg_ts) / 1000.0
                    if dt > 0:
                        eff_rate = len(ecg_samples) / dt
                        print(f"Effective ECG sampling: {eff_rate:.1f} Hz")
                last_ecg_ts = timestamp_ms
            
            # ========== Arrhythmia Detections ==========
            if arr_detections:
                # Filter for abnormal beats with high confidence
                abnormal = [
                    d for d in arr_detections 
                    if d["class_name"] != "Normal (N)" and d["confidence"] >= ARR_CONF_THRESHOLD
                ]
                
                if abnormal:
                    print(f"\n🫀 ARRHYTHMIA DETECTED ({len(abnormal)} abnormal beats):")
                    for det in abnormal[:ARR_MAX_BEATS_PRINT]:
                        print(f"   >>> {det['class_name']}: {det['confidence']:.1%} confidence")
                else:
                    print(f"🫀 ECG: {len(arr_detections)} normal beats detected")
            else:
                print("🫀 ECG: No clear beats detected in chunk")
            
            print("="*70)
    
    except KeyboardInterrupt:
        print("\n\nStopping monitoring...")
    finally:
        ser.close()
        print("Serial closed. Goodbye! 👋")


if __name__ == "__main__":
    main()
