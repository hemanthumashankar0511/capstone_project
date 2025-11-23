#!/usr/bin/env python3
import json
import time
import math
import serial
import shutil
import numpy as np
import pywt
import neurokit2 as nk
import tensorflow as tf

# ==============================
# CONFIG
# ==============================
SERIAL_PORT = "/dev/ttyUSB0"   # Adjust if needed (e.g., /dev/ttyACM0)
BAUD_RATE = 115200

TFLITE_MODEL_PATH = "models/arrhythmia_model.tflite"

# ECG sampling from ESP32: 5s buffer @ 360 Hz = 1800 samples
ECG_SAMPLING_RATE = 360

# Arrhythmia classes (adjust if your labels differ)
ARRHYTHMIA_CLASSES = [
    "Normal (N)",
    "Supraventricular Ectopic (S)",
    "Ventricular Ectopic (V)",
    "Fusion (F)",
    "Unknown (Q)",
]

# ==============================
# Alert thresholds (more realistic)
# ==============================

# Temperature thresholds (°C)
# Normal: ~36.5–37.5
TEMP_FEVER = 37.8          # Mild fever
TEMP_HIGH_FEVER = 39.0     # High fever
TEMP_HYPOTHERMIA = 35.0    # Low body temperature

# SpO2 thresholds (%)
# Normal: ≥ 95%
SPO2_MILD_LOW = 94         # Slightly low
SPO2_CRITICAL_LOW = 90     # Dangerous

# Fall / motion thresholds
ACC_FREEFALL_G = 0.6       # free-fall like
ACC_IMPACT_G = 2.5         # strong impact
GYRO_IMMOBILE = 0.8        # not heavily used now, but kept

# Duration (seconds) condition must be true before alert fires
FEVER_DURATION = 120       # 2 min
HIGH_FEVER_DURATION = 60   # 1 min
HYPO_DURATION = 120        # 2 min
SPO2_MILD_DURATION = 30    # 30 s
SPO2_CRIT_DURATION = 15    # 15 s


# ==============================
# Helper: denoise ECG with wavelets
# ==============================
def denoise_ecg(ecg_signal: np.ndarray) -> np.ndarray:
    """
    Simple wavelet-based ECG denoising using sym4.
    Avoids using pywt.Wavelet object to keep it simple/compatible.
    """
    # Use "sym4" directly
    wavelet_name = "sym4"

    # Determine maximum decomposition level
    maxlev = pywt.dwt_max_level(len(ecg_signal), pywt.Wavelet(wavelet_name).dec_len)

    # Decompose
    coeffs = pywt.wavedec(ecg_signal, wavelet_name, level=maxlev)

    # Soft-threshold detail coefficients
    threshold = 0.04
    for i in range(1, len(coeffs)):
        c = coeffs[i]
        if c is not None and len(c) > 0:
            coeffs[i] = pywt.threshold(c, threshold * np.max(np.abs(c)))

    # Reconstruct
    rec = pywt.waverec(coeffs, wavelet_name)
    return rec[: len(ecg_signal)]


# ==============================
# TFLite model wrapper
# ==============================
class ArrhythmiaTFLiteModel:
    def __init__(self, model_path: str):
        print(f"Loading TFLite model from {model_path} ...")
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

        # Expect shape like (1, 360, 1)
        print("Input details:", self.input_details)
        print("Output details:", self.output_details)

    def predict_beat(self, beat_segment: np.ndarray):
        """
        beat_segment: 1D array of length 360 (already normalized)
        """
        model_input = beat_segment.astype(np.float32).reshape(1, 360, 1)
        self.interpreter.set_tensor(self.input_details[0]["index"], model_input)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])

        probs = output[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        return idx, conf


# ==============================
# Alert timers (to avoid spam)
# ==============================
class TimedAlert:
    def __init__(self, duration_s: float):
        self.duration_s = duration_s
        self.start_time = None
        self.already_alerted = False

    def update(self, condition: bool) -> bool:
        """
        Returns True exactly when an alert should be fired.
        """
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


# Instantiate alert trackers
temp_fever_alert = TimedAlert(FEVER_DURATION)
temp_high_fever_alert = TimedAlert(HIGH_FEVER_DURATION)
temp_hypo_alert = TimedAlert(HYPO_DURATION)
spo2_mild_alert = TimedAlert(SPO2_MILD_DURATION)
spo2_crit_alert = TimedAlert(SPO2_CRIT_DURATION)


# ==============================
# Fall detection (simple heuristic)
# ==============================
def compute_fall_status(accel_dict, gyro_dict):
    """
    accel_dict: {"x":..., "y":..., "z":...} in m/s^2
    gyro_dict:  {"x":..., "y":..., "z":...} typical in deg/s
    """
    ax = accel_dict.get("x", 0.0)
    ay = accel_dict.get("y", 0.0)
    az = accel_dict.get("z", 0.0)
    gx = gyro_dict.get("x", 0.0)
    gy = gyro_dict.get("y", 0.0)
    gz = gyro_dict.get("z", 0.0)

    # Convert accel to g magnitude
    g_mag = math.sqrt(ax**2 + ay**2 + az**2) / 9.81
    gyro_mag = math.sqrt(gx**2 + gy**2 + gz**2)

    status = "NORMAL"
    if g_mag < ACC_FREEFALL_G:
        status = "POSSIBLE_FREEFALL"
    elif g_mag > ACC_IMPACT_G:
        status = "IMPACT"

    return status, g_mag, gyro_mag


# ==============================
# ECG arrhythmia processing
# ==============================
def process_ecg_chunk(ecg_samples, model: ArrhythmiaTFLiteModel):
    """
    ecg_samples: list of ints (0–4095) length ~1800
    Returns: list of dicts with arrhythmia detections
    """
    if not ecg_samples or len(ecg_samples) < 360:
        return []

    ecg = np.array(ecg_samples, dtype=np.float32)

    # crude normalization: map 0–4095 to approx -1..+1
    ecg = (ecg - 2048.0) / 2048.0

    # Denoise
    ecg_denoised = denoise_ecg(ecg)

    # Z-score normalize (for R-peak detection)
    ecg_norm = (ecg_denoised - np.mean(ecg_denoised)) / (np.std(ecg_denoised) + 1e-6)

    # R-peak detection
    try:
        _, rpeaks = nk.ecg_peaks(ecg_norm, sampling_rate=ECG_SAMPLING_RATE)
        r_idx = rpeaks["ECG_R_Peaks"]
    except Exception as e:
        print(f"ECG peak detection failed: {e}")
        return []

    detections = []

    for r in r_idx:
        left = r - 180
        right = r + 180
        if left < 0 or right > len(ecg_norm):
            continue
        beat_segment = ecg_norm[left:right]

        cls_idx, conf = model.predict_beat(beat_segment)
        cls_name = ARRHYTHMIA_CLASSES[cls_idx]

        detections.append(
            {
                "r_index": int(r),
                "class_index": cls_idx,
                "class_name": cls_name,
                "confidence": conf,
            }
        )

    return detections


# ==============================
# Simple ASCII ECG visualization
# ==============================
def print_ecg_ascii(ecg_samples):
    """
    Print a quick ASCII approximation of ECG waveform to the terminal.
    """
    if not ecg_samples:
        return

    try:
        cols = shutil.get_terminal_size().columns
    except OSError:
        cols = 120  # fallback

    strip = ecg_samples[:cols]
    mn, mx = min(strip), max(strip)
    rng = max(mx - mn, 1)

    levels = "▁▂▃▄▅▆▇"
    out_chars = []
    for v in strip:
        idx = int(6 * (v - mn) / rng)  # 0..6
        idx = max(0, min(idx, 6))
        out_chars.append(levels[idx])

    print("ECG waveform (ASCII, first ~line of samples):")
    print("".join(out_chars))


# ==============================
# Main logic
# ==============================
def main():
    # Load TFLite model
    arr_model = ArrhythmiaTFLiteModel(TFLITE_MODEL_PATH)

    # Open serial
    print(f"Opening serial port {SERIAL_PORT} at {BAUD_RATE}...")
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    print("Serial connected ✅")

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            # Only consider JSON lines
            if not (line.startswith("{") and line.endswith("}")):
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print("JSON parse error, line was:", line)
                continue

            timestamp_ms = data.get("timestamp")
            spo2 = data.get("spo2", -1)
            temperature = data.get("temperature", None)
            accel = data.get("accelerometer", {})
            gyro = data.get("gyroscope", {})
            ecg_info = data.get("ecg", {})
            ecg_samples = data.get("ecg_samples", [])

            # --------- ECG Sampling Rate Check + ASCII waveform ---------
            if ecg_samples:
                buffer_seconds = ecg_info.get("buffer_seconds", 5)
                received_rate = len(ecg_samples) / float(buffer_seconds)
                print(f"\n[ECG] samples={len(ecg_samples)} | estimated rate ≈ {received_rate:.1f} Hz")

                # ASCII mini waveform
                print_ecg_ascii(ecg_samples)

            # --------- ECG & Arrhythmia ---------
            arr_detections = []
            if ecg_samples:
                arr_detections = process_ecg_chunk(ecg_samples, arr_model)

            # --------- VITAL ALERTS ---------
            # Temperature alerts
            if temperature is not None and temperature > -100:
                if temp_high_fever_alert.update(temperature >= TEMP_HIGH_FEVER):
                    print(f"!!! ALERT: High Fever detected (T = {temperature:.2f} °C) !!!")
                elif temp_fever_alert.update(temperature >= TEMP_FEVER):
                    print(f"!! ALERT: Fever detected (T = {temperature:.2f} °C) !!")
                if temp_hypo_alert.update(temperature <= TEMP_HYPOTHERMIA):
                    print(f"!!! ALERT: Hypothermia detected (T = {temperature:.2f} °C) !!!")

            # SpO2 alerts
            if spo2 is not None and spo2 > 0:
                if spo2_crit_alert.update(spo2 <= SPO2_CRITICAL_LOW):
                    print(f"!!! ALERT: Severe low SpO₂ ({spo2} %) !!!")
                elif spo2_mild_alert.update(spo2 < SPO2_MILD_LOW):
                    print(f"!! ALERT: Mild low SpO₂ ({spo2} %) !!")

            # --------- Fall heuristic ---------
            fall_status, g_mag, gyro_mag = None, None, None
            if accel and gyro:
                fall_status, g_mag, gyro_mag = compute_fall_status(accel, gyro)

            # --------- Print Summary ---------
            print("\n================ NEW SAMPLE ================")
            print(f"Time (ms): {timestamp_ms}")

            if temperature is not None:
                print(f"Temperature: {temperature:.2f} °C")
            else:
                print("Temperature: N/A")

            print(f"SpO₂: {spo2 if spo2 and spo2 > 0 else 'N/A'} %")

            if accel:
                print(
                    "Accel: x={:.3f}, y={:.3f}, z={:.3f}".format(
                        accel.get("x", 0.0),
                        accel.get("y", 0.0),
                        accel.get("z", 0.0),
                    )
                )
            if gyro:
                print(
                    "Gyro:  x={:.3f}, y={:.3f}, z={:.3f}".format(
                        gyro.get("x", 0.0),
                        gyro.get("y", 0.0),
                        gyro.get("z", 0.0),
                    )
                )

            if fall_status is not None:
                print(
                    f"Fall status (heuristic): {fall_status} | |g|={g_mag:.2f}, |gyro|={gyro_mag:.2f}"
                )

            # ECG info
            if ecg_info:
                print(
                    "ECG: last_value={} | leads_connected={} | sample_rate={}".format(
                        ecg_info.get("value"),
                        ecg_info.get("leads_connected"),
                        ecg_info.get("sample_rate"),
                    )
                )
                print(f"ECG samples chunk length: {len(ecg_samples)}")

            # Arrhythmia detections
            if arr_detections:
                print("Arrhythmia detections in this chunk:")
                for det in arr_detections:
                    cname = det["class_name"]
                    conf = det["confidence"]
                    if cname != "Normal (N)":
                        print(
                            f"  >>> ANOMALY: {cname} (confidence {conf:.1%}) at R-index {det['r_index']}"
                        )
            else:
                print("Arrhythmia: no reliable detections in this chunk.")

    except KeyboardInterrupt:
        print("\nStopping monitor...")
    finally:
        ser.close()
        print("Serial closed. Bye 👋")


if __name__ == "__main__":
    main()
