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
SERIAL_PORT = "/dev/ttyUSB0"   # <-- adjust according to your Pi (use ls /dev/ttyUSB* or /dev/ttyACM*)
BAUD_RATE = 115200

TFLITE_MODEL_PATH = "models/arrhythmia_model.tflite"

# You are sending 5 seconds of data at 360 Hz => 1800 samples
ECG_SAMPLING_RATE = 360

# Arrhythmia classes (adjust if your training labels are different)
ARRHYTHMIA_CLASSES = [
    "Normal (N)",
    "Supraventricular Ectopic (S)",
    "Ventricular Ectopic (V)",
    "Fusion (F)",
    "Unknown (Q)",
]

# Thresholds for alerts
TEMP_FEVER = 37.5
TEMP_HIGH_FEVER = 39.0
TEMP_HYPOTHERMIA = 35.5

SPO2_MILD_LOW = 94
SPO2_CRITICAL_LOW = 90

ACC_FREEFALL_G = 0.6
ACC_IMPACT_G = 2.5
GYRO_IMMOBILE = 0.8  # deg/s

# How long we keep a condition before triggering alert (seconds)
FEVER_DURATION = 60
HYPO_DURATION = 120
SPO2_MILD_DURATION = 30
SPO2_CRIT_DURATION = 15

# ==============================
# Helper: denoise ECG with wavelets
# ==============================
def denoise_ecg(ecg_signal: np.ndarray) -> np.ndarray:
    w = pywt.Wavelet("sym4")
    maxlev = pywt.dwt_max_level(len(ecg_signal), w.dec_len)
    coeffs = pywt.wavedec(ecg_signal, "sym4", level=maxlev)
    threshold = 0.04
    for i in range(1, len(coeffs)):
        coeffs[i] = pywt.threshold(coeffs[i], threshold * np.max(coeffs[i]))
    rec = pywt.waverec(coeffs, "sym4")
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
        # Reshape to model input: (1, 360, 1)
        model_input = beat_segment.astype(np.float32).reshape(1, 360, 1)

        self.interpreter.set_tensor(self.input_details[0]["index"], model_input)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])

        # output shape: (1, num_classes)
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
        Returns True when alert should be fired.
        """
        now = time.time()
        if condition:
            if self.start_time is None:
                self.start_time = now
            if (not self.already_alerted) and (now - self.start_time >= self.duration_s):
                self.already_alerted = True
                return True
        else:
            # Reset if condition not met
            self.start_time = None
            self.already_alerted = False
        return False


temp_fever_alert = TimedAlert(FEVER_DURATION)
temp_high_fever_alert = TimedAlert(30)  # more urgent => shorter
temp_hypo_alert = TimedAlert(HYPO_DURATION)
spo2_mild_alert = TimedAlert(SPO2_MILD_DURATION)
spo2_crit_alert = TimedAlert(SPO2_CRIT_DURATION)


# ==============================
# Fall detection (simple)
# ==============================
def compute_fall_status(accel_dict, gyro_dict):
    """
    accel_dict: {"x":..., "y":..., "z":...} in m/s^2
    gyro_dict:  {"x":..., "y":..., "z":...} in rad/s or deg/s as per sensor (we treat magnitude qualitatively)
    """
    ax = accel_dict["x"]
    ay = accel_dict["y"]
    az = accel_dict["z"]
    gx = gyro_dict["x"]
    gy = gyro_dict["y"]
    gz = gyro_dict["z"]

    # Convert accel to g magnitude
    g_mag = math.sqrt(ax**2 + ay**2 + az**2) / 9.81
    gyro_mag = math.sqrt(gx**2 + gy**2 + gz**2)

    # Very simple heuristic: you can later replace with full state machine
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

    # Convert to numpy & normalize roughly to [-1,1]
    ecg = np.array(ecg_samples, dtype=np.float32)
    # crude normalization: map 0–4095 to ~ -1..+1
    ecg = (ecg - 2048.0) / 2048.0

    # Denoise
    ecg_denoised = denoise_ecg(ecg)

    # Z-score normalize (important for R-peak detection)
    ecg_norm = (ecg_denoised - np.mean(ecg_denoised)) / (np.std(ecg_denoised) + 1e-6)

    # Find R-peaks
    try:
        _, rpeaks = nk.ecg_peaks(ecg_norm, sampling_rate=ECG_SAMPLING_RATE)
        r_idx = rpeaks["ECG_R_Peaks"]
    except Exception as e:
        print(f"ECG peak detection failed: {e}")
        return []

    detections = []

    for r in r_idx:
        # Need 360 samples window centered on R peak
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

            # Sometimes you may get non-JSON logs, skip those
            if not line.startswith("{") or not line.endswith("}"):
                # print("Non-JSON line:", line)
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

            # SpO2 alerts (once spo2 algorithm is valid)
            if spo2 is not None and spo2 > 0:
                if spo2_crit_alert.update(spo2 <= SPO2_CRITICAL_LOW):
                    print(f"!!! ALERT: Severe low SpO2 ({spo2} %) !!!")
                elif spo2_mild_alert.update(spo2 < SPO2_MILD_LOW):
                    print(f"!! ALERT: Mild low SpO2 ({spo2} %) !!")

            # --------- Fall Heuristic ---------
            fall_status, g_mag, gyro_mag = None, None, None
            if accel and gyro:
                fall_status, g_mag, gyro_mag = compute_fall_status(accel, gyro)

            # --------- Print Summary ---------
            print("\n================ NEW SAMPLE ================")
            print(f"Time (ms): {timestamp_ms}")
            print(f"Temperature: {temperature:.2f} °C" if temperature is not None else "Temperature: N/A")
            print(f"SpO2: {spo2 if spo2 > 0 else 'N/A'} %")

            if accel:
                print(f"Accel: x={accel.get('x'):.3f}, y={accel.get('y'):.3f}, z={accel.get('z'):.3f}")
            if gyro:
                print(f"Gyro:  x={gyro.get('x'):.3f}, y={gyro.get('y'):.3f}, z={gyro.get('z'):.3f}")
            if fall_status is not None:
                print(f"Fall status (heuristic): {fall_status} | |g|={g_mag:.2f}, |gyro|={gyro_mag:.2f}")

            # ECG info
            if ecg_info:
                print(
                    f"ECG: last_value={ecg_info.get('value')} | leads_connected={ecg_info.get('leads_connected')} "
                    f"| sample_rate={ecg_info.get('sample_rate')}"
                )
                print(f"ECG samples chunk: {len(ecg_samples)} points")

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
                        # Uncomment below if you want to see normal beats too
                        # print(f"  Beat: {cname} (confidence {conf:.1%}) at R-index {det['r_index']}")
                        pass
            else:
                print("Arrhythmia: no reliable detections in this chunk.")

            # loop continues for next line

    except KeyboardInterrupt:
        print("\nStopping monitor...")
    finally:
        ser.close()
        print("Serial closed. Bye 👋")
        

if __name__ == "__main__":
    main()
