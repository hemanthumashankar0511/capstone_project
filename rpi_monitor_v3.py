#!/usr/bin/env python3
"""
Complete Raspberry Pi Health Monitoring System
Receives data from ESP32 via USB and performs real-time arrhythmia detection
"""

import json
import time
import math
import serial
import numpy as np
import pywt
from scipy import signal, stats
import tensorflow as tf
from datetime import datetime
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================
SERIAL_PORT = "/dev/ttyUSB0"  # Change to /dev/ttyACM0 if needed
BAUD_RATE = 115200

TFLITE_MODEL_PATH = "clinical_arrhythmia_model.tflite"

# ECG sampling rate (MUST match ESP32!)
ECG_SAMPLING_RATE = 360  # Hz

# Arrhythmia classes (MUST match training order!)
ARRHYTHMIA_CLASSES = [
    "Normal (N)",
    "Supraventricular (S)", 
    "Ventricular (V)",
    "Fusion (F)",
    "Unknown (Q)",
]

# ============================================================================
# ALERT THRESHOLDS
# ============================================================================
# Temperature (°C)
TEMP_FEVER = 37.8
TEMP_HIGH_FEVER = 39.0
TEMP_HYPOTHERMIA = 35.0

# SpO2 (%)
SPO2_MILD_LOW = 94
SPO2_CRITICAL_LOW = 90

# Motion (g, deg/s)
ACC_FREEFALL_G = 0.6
ACC_IMPACT_G = 3.0

# Alert durations (seconds)
FEVER_DURATION = 45
HYPO_DURATION = 90
SPO2_MILD_DURATION = 20
SPO2_CRIT_DURATION = 10

# Arrhythmia alerting
ARR_CONF_THRESHOLD = 0.75  # Only alert if >75% confidence
ARR_MAX_BEATS_PRINT = 5

# ============================================================================
# ECG PREPROCESSING (MATCH TRAINING!)
# ============================================================================
class ECGPreprocessor:
    """Advanced ECG preprocessing matching training pipeline"""
    
    def __init__(self, sampling_rate=360):
        self.sampling_rate = sampling_rate
    
    def denoise_wavelet(self, signal_data):
        """Wavelet denoising with sym4"""
        if len(signal_data) == 0:
            return signal_data
        
        w = pywt.Wavelet('sym4')
        maxlev = pywt.dwt_max_level(len(signal_data), w.dec_len)
        maxlev = max(1, min(maxlev, 6))
        
        coeffs = pywt.wavedec(signal_data, 'sym4', level=maxlev)
        
        # Adaptive thresholding
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(signal_data)))
        
        for i in range(1, len(coeffs)):
            coeffs[i] = pywt.threshold(coeffs[i], threshold, mode='soft')
        
        rec = pywt.waverec(coeffs, 'sym4')
        return rec[:len(signal_data)]
    
    def baseline_correction(self, signal_data):
        """Remove baseline wander using high-pass filter"""
        b, a = signal.butter(3, 0.5/(self.sampling_rate/2), 'high')
        return signal.filtfilt(b, a, signal_data)
    
    def normalize(self, signal_data):
        """Z-score normalization"""
        mean = np.mean(signal_data)
        std = np.std(signal_data)
        if std < 1e-6:
            return np.zeros_like(signal_data)
        return (signal_data - mean) / std
    
    def preprocess(self, raw_ecg):
        """Complete preprocessing pipeline"""
        # Convert to numpy
        ecg = np.array(raw_ecg, dtype=np.float32)
        
        # Denoise
        ecg_clean = self.denoise_wavelet(ecg)
        
        # Baseline correction
        ecg_clean = self.baseline_correction(ecg_clean)
        
        # Normalize
        ecg_clean = self.normalize(ecg_clean)
        
        return ecg_clean

# ============================================================================
# TFLITE MODEL WRAPPER
# ============================================================================
class ArrhythmiaTFLiteModel:
    """TFLite model for arrhythmia detection"""
    
    def __init__(self, model_path):
        print(f"Loading TFLite model from {model_path}...")
        
        try:
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            
            # Get expected input shape
            in_shape = self.input_details[0]["shape"]
            self.expected_len = int(in_shape[1])  # Should be 360
            
            print(f"✓ Model loaded successfully")
            print(f"  Input shape: {in_shape}")
            print(f"  Expected ECG length: {self.expected_len} samples")
            print(f"  Output classes: {len(ARRHYTHMIA_CLASSES)}")
            
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            print(f"\nMake sure you have converted your Keras model to TFLite:")
            print(f"  model = keras.models.load_model('clinical_arrhythmia_model.keras')")
            print(f"  converter = tf.lite.TFLiteConverter.from_keras_model(model)")
            print(f"  tflite_model = converter.convert()")
            print(f"  with open('clinical_arrhythmia_model.tflite', 'wb') as f:")
            print(f"      f.write(tflite_model)")
            sys.exit(1)
    
    def predict_beat(self, beat_segment):
        """
        Predict arrhythmia class for a single beat
        
        Args:
            beat_segment: 1D numpy array of length 360 (normalized)
        
        Returns:
            (class_index, confidence)
        """
        if len(beat_segment) != self.expected_len:
            raise ValueError(f"Expected {self.expected_len} samples, got {len(beat_segment)}")
        
        # Reshape to (1, 360, 1)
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

# ============================================================================
# SIMPLE R-PEAK DETECTION (No NeuroKit2 dependency)
# ============================================================================
def detect_r_peaks_simple(ecg_normalized, sampling_rate=360):
    """
    Simple R-peak detection using threshold and minimum distance
    
    Args:
        ecg_normalized: Normalized ECG signal
        sampling_rate: Sampling rate in Hz
    
    Returns:
        List of R-peak indices
    """
    # Find local maxima
    from scipy.signal import find_peaks
    
    # Parameters
    min_distance = int(0.3 * sampling_rate)  # 300ms minimum between R-peaks
    height_threshold = 0.5  # Adjust based on normalized signal
    
    # Find peaks
    peaks, properties = find_peaks(
        ecg_normalized,
        height=height_threshold,
        distance=min_distance
    )
    
    return peaks

# ============================================================================
# ALERT TIMERS
# ============================================================================
class TimedAlert:
    """Alert timer to avoid spam"""
    
    def __init__(self, duration_s):
        self.duration_s = duration_s
        self.start_time = None
        self.already_alerted = False
    
    def update(self, condition):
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

# ============================================================================
# FALL DETECTION
# ============================================================================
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

# ============================================================================
# ECG ARRHYTHMIA PROCESSING
# ============================================================================
def process_ecg_chunk(raw_ecg_samples, model, preprocessor):
    """
    Process ECG chunk and detect arrhythmias
    
    Args:
        raw_ecg_samples: List of ADC values (0-4095)
        model: TFLite model instance
        preprocessor: ECG preprocessor instance
    
    Returns:
        List of detection dictionaries
    """
    if not raw_ecg_samples or len(raw_ecg_samples) < model.expected_len:
        return []
    
    # Preprocess ECG
    ecg_normalized = preprocessor.preprocess(raw_ecg_samples)
    
    # Detect R-peaks
    try:
        r_peaks = detect_r_peaks_simple(ecg_normalized, ECG_SAMPLING_RATE)
    except Exception as e:
        print(f"R-peak detection failed: {e}")
        return []
    
    if len(r_peaks) == 0:
        return []
    
    detections = []
    half_window = model.expected_len // 2  # 180 samples
    
    for r_idx in r_peaks:
        left = r_idx - half_window
        right = r_idx + half_window
        
        # Check bounds
        if left < 0 or right > len(ecg_normalized):
            continue
        
        # Extract beat segment
        beat_segment = ecg_normalized[left:right]
        
        # Verify length
        if len(beat_segment) != model.expected_len:
            continue
        
        # Predict
        try:
            class_idx, confidence = model.predict_beat(beat_segment)
            class_name = ARRHYTHMIA_CLASSES[class_idx]
            
            detections.append({
                "r_index": int(r_idx),
                "timestamp_sample": int(r_idx),
                "class_index": class_idx,
                "class_name": class_name,
                "confidence": confidence,
            })
        except Exception as e:
            print(f"Prediction failed for beat at R={r_idx}: {e}")
            continue
    
    return detections

# ============================================================================
# STATISTICS TRACKING
# ============================================================================
class HealthStats:
    """Track health statistics over time"""
    
    def __init__(self):
        self.total_packets = 0
        self.total_ecg_samples = 0
        self.total_beats_detected = 0
        self.abnormal_beats = 0
        self.start_time = time.time()
    
    def update(self, ecg_samples_count, detections):
        self.total_packets += 1
        self.total_ecg_samples += ecg_samples_count
        self.total_beats_detected += len(detections)
        self.abnormal_beats += sum(1 for d in detections if d["class_name"] != "Normal (N)")
    
    def print_summary(self):
        runtime = time.time() - self.start_time
        print(f"\n{'='*70}")
        print("MONITORING STATISTICS")
        print(f"{'='*70}")
        print(f"Runtime:          {runtime:.1f} seconds")
        print(f"Packets received: {self.total_packets}")
        print(f"ECG samples:      {self.total_ecg_samples}")
        print(f"Beats detected:   {self.total_beats_detected}")
        print(f"Abnormal beats:   {self.abnormal_beats}")
        if self.total_beats_detected > 0:
            abnormal_pct = (self.abnormal_beats / self.total_beats_detected) * 100
            print(f"Abnormal rate:    {abnormal_pct:.2f}%")
        print(f"{'='*70}\n")

# ============================================================================
# MAIN MONITORING LOOP
# ============================================================================
def main():
    print("="*70)
    print("CLINICAL-GRADE HEALTH MONITORING SYSTEM")
    print("Real-time Arrhythmia Detection with TFLite")
    print("="*70)
    print()
    
    # Initialize components
    preprocessor = ECGPreprocessor(sampling_rate=ECG_SAMPLING_RATE)
    model = ArrhythmiaTFLiteModel(TFLITE_MODEL_PATH)
    stats = HealthStats()
    
    # Open serial connection
    print(f"Opening serial port {SERIAL_PORT} at {BAUD_RATE}...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("✓ Serial connected\n")
    except Exception as e:
        print(f"✗ Failed to open serial port: {e}")
        print(f"\nTroubleshooting:")
        print(f"  1. Check connection: ls /dev/tty*")
        print(f"  2. Set permissions: sudo chmod 666 {SERIAL_PORT}")
        print(f"  3. Verify ESP32 is connected and code is running")
        sys.exit(1)
    
    print("Waiting for data stream...")
    print("(Will auto-start when JSON packets detected)\n")
    
    # Wait for start marker OR first JSON packet (more flexible)
    startup_timeout = 10  # seconds
    start_time = time.time()
    data_stream_started = False
    
    while not data_stream_started:
        if time.time() - start_time > startup_timeout:
            print("⚠️  Timeout waiting for start marker, continuing anyway...")
            break
        
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        
        if not line:
            continue
        
        # Check for start marker OR valid JSON
        if line == "JSON_DATA_START":
            print("✓ Found JSON_DATA_START marker\n")
            data_stream_started = True
            break
        elif line.startswith("{") and line.endswith("}"):
            print("✓ Found JSON data stream (no marker needed)\n")
            # Process this line immediately since it's valid data
            try:
                data = json.loads(line)
                print(f"First packet timestamp: {data.get('timestamp')}ms")
                # Put it back for processing in main loop (we'll handle it there)
            except:
                pass
            data_stream_started = True
            break
        else:
            # Print non-JSON lines for debugging
            if line:
                print(f"  Debug: {line}")
    
    print("\n" + "="*70)
    print("MONITORING ACTIVE - Press Ctrl+C to stop")
    print("="*70)
    print()
    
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
                print(f"JSON parse error: {line[:100]}...")
                continue
            
            # Extract data
            timestamp_ms = data.get("timestamp")
            spo2 = data.get("spo2", -1)
            temperature = data.get("temperature")
            accel = data.get("accelerometer", {})
            gyro = data.get("gyroscope", {})
            ecg_info = data.get("ecg", {})
            ecg_samples = data.get("ecg_samples", [])
            
            # Update statistics
            stats.update(len(ecg_samples), [])
            
            # ========== Process ECG & Arrhythmia ==========
            arr_detections = []
            if ecg_samples and len(ecg_samples) >= model.expected_len:
                arr_detections = process_ecg_chunk(ecg_samples, model, preprocessor)
                stats.total_beats_detected += len(arr_detections)
                stats.abnormal_beats += sum(1 for d in arr_detections if d["class_name"] != "Normal (N)")
            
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
            now_str = datetime.now().strftime('%H:%M:%S')
            print(f"\n[{now_str}] Packet #{stats.total_packets} (Time: {timestamp_ms}ms)")
            print("-" * 70)
            
            # Vitals
            if temperature is not None and temperature > -100:
                temp_status = "✓" if 36.0 <= temperature <= 37.5 else "⚠️"
                print(f"  {temp_status} Temperature: {temperature:.2f}°C")
            
            if spo2 is not None and spo2 > 0:
                spo2_status = "✓" if spo2 >= 95 else "⚠️"
                print(f"  {spo2_status} SpO2: {spo2}%")
            
            # Motion
            if accel:
                print(f"  📊 Accel: x={accel.get('x',0):.2f}, y={accel.get('y',0):.2f}, z={accel.get('z',0):.2f} m/s²")
            
            if fall_status and fall_status != "NORMAL":
                print(f"  ⚠️  Fall Status: {fall_status} (|g|={g_mag:.2f}g)")
            
            # ECG
            if ecg_samples:
                print(f"  🫀 ECG: {len(ecg_samples)} samples @ {ECG_SAMPLING_RATE}Hz")
                
                # Estimate effective sampling rate
                if timestamp_ms and last_ecg_ts:
                    dt = (timestamp_ms - last_ecg_ts) / 1000.0
                    if dt > 0:
                        eff_rate = len(ecg_samples) / dt
                        rate_status = "✓" if 350 <= eff_rate <= 370 else "⚠️"
                        print(f"     {rate_status} Effective rate: {eff_rate:.1f} Hz")
                last_ecg_ts = timestamp_ms
            
            # ========== Arrhythmia Detections ==========
            if arr_detections:
                # Filter abnormal beats
                abnormal = [
                    d for d in arr_detections 
                    if d["class_name"] != "Normal (N)" and d["confidence"] >= ARR_CONF_THRESHOLD
                ]
                
                if abnormal:
                    print(f"\n  💔 ARRHYTHMIA DETECTED ({len(abnormal)} abnormal beats):")
                    for det in abnormal[:ARR_MAX_BEATS_PRINT]:
                        confidence_bar = "█" * int(det['confidence'] * 10)
                        print(f"     >>> {det['class_name']}: {det['confidence']:.1%} {confidence_bar}")
                else:
                    print(f"  💚 ECG: {len(arr_detections)} normal beats")
            elif ecg_samples:
                print(f"  ⚠️  ECG: No clear beats detected (may need better signal)")
            
            # Print separator
            print("-" * 70)
            
            # Print stats every 50 packets
            if stats.total_packets % 50 == 0:
                stats.print_summary()
    
    except KeyboardInterrupt:
        print("\n\nStopping monitoring...")
        stats.print_summary()
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        ser.close()
        print("\nSerial closed. Goodbye! 👋\n")

if __name__ == "__main__":
    main()
