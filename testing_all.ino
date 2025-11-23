// Complete_Health_Monitor_All_Sensors_360Hz_ECG_LO_optional_spo2_fixed.ino
// ALL SENSORS: SpO2 (percentage only), Temperature, Accelerometer, ECG sampled at 360 Hz
// LO+ / LO- are optional: if they appear unused, the sketch will still sample ECG and report leads_connected = true
// SpO2 percentage reported only when valid (uses 3-sample smoothing)

#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "MAX30105.h"
#include "spo2_algorithm.h"

// ESP32 ADC & timer headers
#include "driver/adc.h"
#include "soc/adc_channel.h"
#include "soc/adc_periph.h"
#include "esp_timer.h"

// ============================================================================
// PIN DEFINITIONS
// ============================================================================
#define SDA_PIN 21
#define SCL_PIN 22
#define DS18B20_PIN 4
#define ECG_PIN 36        // GPIO36 = ADC1_CHANNEL_0
#define LO_PLUS_PIN 34    // set to -1 if you want LO+ unused
#define LO_MINUS_PIN 35   // set to -1 if you want LO- unused


// ============================================================================
// SENSOR OBJECTS
// ============================================================================
MAX30105 particleSensor;
Adafruit_MPU6050 mpu;
OneWire oneWire(DS18B20_PIN);
DallasTemperature tempSensor(&oneWire);

// ============================================================================
// SPO2 VARIABLES (100 samples = ~10 seconds at 100Hz)
// ============================================================================
#define SPO2_BUFFER_SIZE 100
uint32_t irBuffer[SPO2_BUFFER_SIZE];
uint32_t redBuffer[SPO2_BUFFER_SIZE];
int32_t spo2 = -1;
int8_t validSPO2 = 0;
int32_t heartRate = 0;  // Calculated but NOT displayed
int8_t validHeartRate = 0;
int bufferIndex = 0;
bool bufferReady = false;

// SpO2 smoothing: keep last 3 valid readings
int32_t lastValidSpo2[3] = {-1, -1, -1};
int spo2Index = 0;
// Sampling control for SpO2
const unsigned long SPO2_SAMPLE_INTERVAL_MS = 10; // 100 Hz -> 10 ms
unsigned long lastSpo2SampleMs = 0;


// ============================================================================
// TIMING VARIABLES
// ============================================================================
unsigned long lastDataSend = 0;
unsigned long lastTempRead = 0;
const unsigned long SEND_INTERVAL = 1000;
const unsigned long TEMP_INTERVAL = 3000;
// DS18B20 conversion timing (for 12-bit resolution)
const unsigned long DS18B20_CONVERSION_MS = 750;
unsigned long lastTempRequestMs = 0;
bool tempRequestPending = false;


// ============================================================================
// ECG (360 Hz) using esp_timer + ADC1 low-level API
// ============================================================================
const int ECG_SAMPLE_RATE = 360;            // Hz (requested)
const size_t ECG_BUFFER_SECONDS = 5;        // keep last 5 seconds by default
const size_t ECG_BUFFER_SIZE = ECG_BUFFER_SECONDS * ECG_SAMPLE_RATE;

volatile uint16_t ecgBuffer[ECG_BUFFER_SIZE]; // raw ADC values (0-4095)
volatile size_t ecgWriteIndex = 0;
volatile uint32_t ecgSampleCount = 0;        // total samples collected (wraps eventually)
volatile uint16_t latestECGValue = 0;        // most recent sample (for JSON)
bool ecg_ok = false;

// ============================================================================
// SENSOR STATUS
// ============================================================================
bool max30102_ok = false;
bool mpu6050_ok = false;
bool ds18b20_ok = false;
float currentTemp = -127.0;

// ============================================================================
// Forward declarations
// ============================================================================
void onEcgTimer(void* arg);
bool loPinsAppearUnused();             // heuristic to decide if LO pins are unused
bool loPinsAreActive();                // whether LO pins are connected to the module outputs
int readLoPlus();                      // safe read with -1 check
int readLoMinus();
// NEW: forward declaration
void appendEcgSamplesJSON(String &json, size_t windowSamples);

// ============================================================================
// esp_timer callback (keeps it short)
// ============================================================================
void onEcgTimer(void* arg) {
  // Read raw ADC from ADC1 channel 0 (GPIO36). Keep quick.
  uint16_t raw = adc1_get_raw(ADC1_CHANNEL_0);
  latestECGValue = raw;
  ecgBuffer[ecgWriteIndex] = raw;
  ecgWriteIndex++;
  if (ecgWriteIndex >= ECG_BUFFER_SIZE) ecgWriteIndex = 0;
  ecgSampleCount++;
}

// ============================================================================
// Setup
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(1500);

  Serial.println("\n╔═══════════════════════════════════════════════╗");
  Serial.println("║   Health Monitor - All Sensors (SpO2 Only)   ║");
  Serial.println("╚═══════════════════════════════════════════════╝\n");

  // Initialize I2C
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  // ========== MAX30102 for SpO2 ==========
  Serial.print("Initializing MAX30102... ");
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("FAILED");
    max30102_ok = false;
  } else {
    // CRITICAL SpO2 settings
    byte ledBrightness = 50;
    byte sampleAverage = 4;
    byte ledMode = 2;
    byte sampleRate = 100;
    byte pulseWidth = 411;
    int adcRange = 4096;

    particleSensor.setup(ledBrightness, sampleAverage, ledMode, sampleRate, pulseWidth, adcRange);

    // MATCHED LED currents for accurate SpO2
    particleSensor.setPulseAmplitudeRed(0x1F);
    particleSensor.setPulseAmplitudeIR(0x1F);

    // Clear buffer
    while (particleSensor.available()) {
      particleSensor.getRed();
      particleSensor.getIR();
      particleSensor.nextSample();
    }

    max30102_ok = true;
    Serial.println("OK (SpO2 mode)");
  }

  // ========== MPU6050 ==========
  Serial.print("Initializing MPU6050... ");
  if (!mpu.begin()) {
    Serial.println("FAILED");
    mpu6050_ok = false;
  } else {
    mpu.setAccelerometerRange(MPU6050_RANGE_2_G);
    mpu.setGyroRange(MPU6050_RANGE_250_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
    mpu6050_ok = true;
    Serial.println("OK");
  }

  // ========== DS18B20 ==========
  Serial.print("Initializing DS18B20... ");
  tempSensor.begin();
  int deviceCount = tempSensor.getDeviceCount();

  if (deviceCount == 0) {
    Serial.println("FAILED (no devices)");
    ds18b20_ok = false;
  } else {
    tempSensor.setResolution(12);
    tempSensor.setWaitForConversion(false);
    ds18b20_ok = true;
    Serial.printf("OK (%d device)\n", deviceCount);
  }

  // ========== AD8232 ECG ==========
  Serial.print("Initializing AD8232... ");
  // Configure LO pin modes only if valid pin numbers
#if (LO_PLUS_PIN >= 0)
  pinMode(LO_PLUS_PIN, INPUT);
#endif
#if (LO_MINUS_PIN >= 0)
  pinMode(LO_MINUS_PIN, INPUT);
#endif

  // Configure ADC1 for GPIO36 (ADC1_CHANNEL_0)
  adc1_config_width(ADC_WIDTH_BIT_12);                 // 12-bit (0-4095)
  adc1_config_channel_atten(ADC1_CHANNEL_0, ADC_ATTEN_DB_11); // attenuation for ~0-3.6V

  // Create & start an esp_timer to call onEcgTimer periodically
  const uint64_t alarm_us = 1000000ULL / ECG_SAMPLE_RATE; // 1000000/360 = 2777
  esp_timer_handle_t periodic_timer = NULL;
  esp_timer_create_args_t periodic_timer_args = {
    .callback = &onEcgTimer,
    .arg = NULL,
    .name = "ecg_timer"
  };

  esp_err_t err = esp_timer_create(&periodic_timer_args, &periodic_timer);
  if (err != ESP_OK) {
    Serial.println("Failed to create esp_timer");
    ecg_ok = false;
  } else {
    err = esp_timer_start_periodic(periodic_timer, alarm_us);
    if (err != ESP_OK) {
      Serial.println("Failed to start esp_timer");
      ecg_ok = false;
    } else {
      ecg_ok = true;
      Serial.println("OK (ECG 360Hz using esp_timer)");
    }
  }

  // --- Quick startup diagnostics (brief) ---
  Serial.print("esp_timer start result: ");
  Serial.println(err);
  delay(100);

  // ========== Summary ==========
  Serial.println("\n╔═══════════════════════════════════════════════╗");
  Serial.println("║            SENSOR STATUS                      ║");
  Serial.println("╠═══════════════════════════════════════════════╣");
  Serial.printf("║ MAX30102 (SpO2):        %-21s ║\n", max30102_ok ? "✓ READY" : "✗ FAILED");
  Serial.printf("║ MPU6050 (Motion):       %-21s ║\n", mpu6050_ok ? "✓ READY" : "✗ FAILED");
  Serial.printf("║ DS18B20 (Temperature):  %-21s ║\n", ds18b20_ok ? "✓ READY" : "✗ FAILED");
  Serial.printf("║ AD8232 (ECG):           %-21s ║\n", ecg_ok ? "✓ READY" : "✗ FAILED");
  Serial.println("╚═══════════════════════════════════════════════╝\n");

  if (max30102_ok) {
    Serial.println("SpO2 Instructions:");
    Serial.println("  1. Place finger GENTLY on sensor");
    Serial.println("  2. Cover sensor completely");
    Serial.println("  3. Keep STILL for 10 seconds");
    Serial.println("  4. Wait for SpO2 reading\n");
  }

  Serial.println("JSON_DATA_START\n");

  // Initial temp reading
 if (ds18b20_ok) {
  tempSensor.requestTemperatures();   // start first conversion
  lastTempRequestMs = millis();
  tempRequestPending = true;
}


  delay(500);
}

// ============================================================================
// UPDATE SPO2 (Continuous collection)
// ============================================================================
// ============================================================================
// UPDATE SPO2 (timed sampling at ~100 Hz, debug prints when algorithm runs)
// ============================================================================
void updateSpO2() {
  if (!max30102_ok) return;

  unsigned long now = millis();
  // Sample at roughly 100 Hz (10 ms)
  if (now - lastSpo2SampleMs < SPO2_SAMPLE_INTERVAL_MS) {
    // Still waiting for next sample
    return;
  }
  lastSpo2SampleMs = now;

  // Only read when sensor has values available to avoid duplicate reads
  // (MAX30105 library has available() but sometimes it requires checking)
  // We'll read the current sample
  uint32_t irValue = particleSensor.getIR();
  uint32_t redValue = particleSensor.getRed();

  // Basic signal checks
  if (irValue < 10000 || irValue >= 262143 || redValue >= 262143) {
    // Bad signal / saturated; reset buffer collection
    bufferIndex = 0;
    bufferReady = false;
    // advance sensor pointer
    particleSensor.nextSample();
    return;
  }

  // Store sample into buffer
  if (bufferIndex < SPO2_BUFFER_SIZE) {
    irBuffer[bufferIndex] = irValue;
    redBuffer[bufferIndex] = redValue;
    bufferIndex++;
    if (bufferIndex >= SPO2_BUFFER_SIZE) {
      bufferReady = true;
    }
  }

  // If buffer ready -> call algorithm
  if (bufferReady) {
    int32_t local_spo2 = -1;
    int8_t local_validSPO2 = 0;
    int32_t local_hr = 0;
    int8_t local_validHR = 0;

    // Run Maxim algorithm (this uses SPO2_BUFFER_SIZE samples)
    maxim_heart_rate_and_oxygen_saturation(
      irBuffer,
      SPO2_BUFFER_SIZE,
      redBuffer,
      &local_spo2,
      &local_validSPO2,
      &local_hr,
      &local_validHR
    );

    // Debug print: algorithm outputs
    Serial.printf("SPO2 ALGO -> spo2=%ld valid=%d hr=%ld validHR=%d\n",
                  local_spo2, local_validSPO2, local_hr, local_validHR);

    // Use only valid results
    if (local_validSPO2 && local_spo2 > 70 && local_spo2 <= 100) {
      // store into smoothing buffer
      lastValidSpo2[spo2Index] = local_spo2;
      spo2Index = (spo2Index + 1) % 3;
      // also update global spo2 & valid flag so other code can read immediate value
      spo2 = local_spo2;
      validSPO2 = 1;
    } else {
      // Mark invalid; keep previous smoothed values
      validSPO2 = 0;
      Serial.println("SPO2 ALG returned invalid or out-of-range value");
    }

    // Reset buffer for next window
    bufferIndex = 0;
    bufferReady = false;
  }

  // advance sensor FIFO pointer
  particleSensor.nextSample();
}

// ============================================================================
// UPDATE TEMPERATURE
// ============================================================================
void updateTemperature() {
  if (!ds18b20_ok) return;

  unsigned long now = millis();

  // If a conversion is pending and enough time has passed, read it
  if (tempRequestPending && (now - lastTempRequestMs >= DS18B20_CONVERSION_MS)) {
    float temp = tempSensor.getTempCByIndex(0);
    if (temp != DEVICE_DISCONNECTED_C && temp > -50 && temp < 100) {
      currentTemp = temp;
    } else {
      // keep previous value (or set to a sentinel) — don't overwrite with -127
    }

    // start next conversion (non-blocking)
    tempSensor.requestTemperatures();
    lastTempRequestMs = now;
    tempRequestPending = true;
    return;
  }

  // If no conversion pending (shouldn't happen often), request one
  if (!tempRequestPending) {
    tempSensor.requestTemperatures();
    lastTempRequestMs = now;
    tempRequestPending = true;
  }
}


// ============================================================================
// LO pin helpers
// ============================================================================
int readLoPlus() {
#if (LO_PLUS_PIN >= 0)
  return digitalRead(LO_PLUS_PIN);
#else
  return -1;
#endif
}
int readLoMinus() {
#if (LO_MINUS_PIN >= 0)
  return digitalRead(LO_MINUS_PIN);
#else
  return -1;
#endif
}

// Decide if LO pins are being used (driven) by sampling them quickly.
// If pins are not defined (<0) we return false (unused).
bool loPinsAreActive() {
#if (LO_PLUS_PIN < 0) || (LO_MINUS_PIN < 0)
  return false;
#else
  const int samples = 5;
  int stableCountPlus = 0;
  int stableCountMinus = 0;
  int prevP = digitalRead(LO_PLUS_PIN);
  int prevM = digitalRead(LO_MINUS_PIN);
  for (int i = 0; i < samples; ++i) {
    int p = digitalRead(LO_PLUS_PIN);
    int m = digitalRead(LO_MINUS_PIN);
    if (p == prevP) stableCountPlus++;
    if (m == prevM) stableCountMinus++;
    delay(2);
  }
  // If both pins show stable driven levels (not noisy floating) we consider them active.
  // This does not guarantee they indicate "connected" vs "disconnected" — just that the module drives them.
  return (stableCountPlus >= samples && stableCountMinus >= samples);
#endif
}

// Heuristic: do LO pins look unused? (true => unused)
bool loPinsAppearUnused() {
  return !loPinsAreActive();
}
// Append last `windowSamples` ECG values to JSON as "ecg_samples":[...]
void appendEcgSamplesJSON(String &json, size_t windowSamples) {
  if (!ecg_ok) {
    json += "\"ecg_samples\":[]";
    return;
  }

  if (windowSamples > ECG_BUFFER_SIZE) windowSamples = ECG_BUFFER_SIZE;

  // get a stable copy of write index
  size_t startIdx;
  noInterrupts();
  size_t widx = ecgWriteIndex;
  // we want last `windowSamples` samples: from (widx - windowSamples) .. (widx-1)
  startIdx = (widx + ECG_BUFFER_SIZE - windowSamples) % ECG_BUFFER_SIZE;
  interrupts();

  json += "\"ecg_samples\":[";
  for (size_t i = 0; i < windowSamples; ++i) {
    size_t idx = startIdx + i;
    if (idx >= ECG_BUFFER_SIZE) idx -= ECG_BUFFER_SIZE;

    uint16_t sample;
    noInterrupts();
    sample = ecgBuffer[idx];
    interrupts();

    json += String(sample);
    if (i < windowSamples - 1) json += ",";
  }
  json += "]";
}

// Return the average of the last valid SPO2 readings (or -1 if none)
int32_t getSmoothedSpO2() {
  int count = 0;
  int32_t sum = 0;
  for (int i = 0; i < 3; i++) {
    if (lastValidSpo2[i] > 0) {
      sum += lastValidSpo2[i];
      count++;
    }
  }
  if (count > 0) return sum / count;
  return -1;
}

// ============================================================================
// BUILD JSON
// ============================================================================
String readSensorsJSON() {
  String json = "{";

  json += "\"timestamp\":" + String(millis()) + ",";

  // ========== SPO2 ONLY (NO HEART RATE) ==========
  if (max30102_ok) {
    uint32_t irValue = particleSensor.getIR();
    uint32_t redValue = particleSensor.getRed();
    bool saturated = (irValue >= 200000 || redValue >= 200000);

    if (irValue > 10000 && !saturated) {
      // Return smoothed SPO2 only if algorithm reported a valid reading
      int32_t smoothedSpo2 = getSmoothedSpO2();

      int32_t spo2_out = -1;
      if (smoothedSpo2 > 0 && validSPO2) {
        spo2_out = smoothedSpo2;
      }

      json += "\"spo2\":" + String(spo2_out) + ",";
      json += "\"finger_detected\":true,";
      json += "\"ir_value\":" + String(irValue) + ",";
      json += "\"red_value\":" + String(redValue) + ",";
      json += "\"saturated\":false,";

      // Collection progress
      int progress = (bufferIndex * 100) / SPO2_BUFFER_SIZE;
      json += "\"spo2_progress\":" + String(progress) + ",";

    } else if (saturated) {
      json += "\"spo2\":-1,";
      json += "\"finger_detected\":true,";
      json += "\"ir_value\":" + String(irValue) + ",";
      json += "\"red_value\":" + String(redValue) + ",";
      json += "\"saturated\":true,";
      json += "\"spo2_progress\":0,";

    } else {
      json += "\"spo2\":-1,";
      json += "\"finger_detected\":false,";
      json += "\"ir_value\":" + String(irValue) + ",";
      json += "\"red_value\":" + String(redValue) + ",";
      json += "\"saturated\":false,";
      json += "\"spo2_progress\":0,";
    }
  } else {
    json += "\"spo2\":-1,";
    json += "\"finger_detected\":false,";
    json += "\"ir_value\":0,";
    json += "\"red_value\":0,";
    json += "\"saturated\":false,";
    json += "\"spo2_progress\":0,";
  }

// ========== TEMPERATURE ==========
unsigned long temp_age_ms = 0;
if (lastTempRequestMs != 0) temp_age_ms = millis() - lastTempRequestMs;

// Indicate presence flag so downstream knows if DS18B20 was detected at startup.
bool ds18b20_present = ds18b20_ok;

// temperature value (currentTemp already updated by updateTemperature())
json += "\"temperature\":" + String(currentTemp, 2) + ",";
json += "\"temp_age_ms\":" + String(temp_age_ms) + ",";
json += "\"ds18b20_present\":" + String(ds18b20_present ? "true" : "false") + ",";


  // ========== ACCELEROMETER & GYROSCOPE ==========
  if (mpu6050_ok) {
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    json += "\"accelerometer\":{";
    json += "\"x\":" + String(a.acceleration.x, 3) + ",";
    json += "\"y\":" + String(a.acceleration.y, 3) + ",";
    json += "\"z\":" + String(a.acceleration.z, 3);
    json += "},";

    json += "\"gyroscope\":{";
    json += "\"x\":" + String(g.gyro.x, 3) + ",";
    json += "\"y\":" + String(g.gyro.y, 3) + ",";
    json += "\"z\":" + String(g.gyro.z, 3);
    json += "},";
  } else {
    json += "\"accelerometer\":{\"x\":0,\"y\":0,\"z\":0},";
    json += "\"gyroscope\":{\"x\":0,\"y\":0,\"z\":0},";
  }

  // ========== ECG ==========
  if (ecg_ok) {
    uint16_t ecgValue = latestECGValue;

    bool leads_connected = true;
    if (loPinsAreActive()) {
      int lo_plus_state = readLoPlus();
      int lo_minus_state = readLoMinus();
      if (lo_plus_state == HIGH || lo_minus_state == HIGH) {
        leads_connected = false;
      }
    }

    json += "\"ecg\":{";
    json += "\"value\":" + String(ecgValue) + ",";
    json += "\"leads_connected\":" + String(leads_connected ? "true" : "false") + ",";
    json += "\"sample_rate\":" + String(ECG_SAMPLE_RATE) + ",";
    json += "\"buffer_seconds\":" + String(ECG_BUFFER_SECONDS);
    json += "}";

  } else {
    json += "\"ecg\":{\"value\":0,\"leads_connected\":false}";
  }

  // NEW: append last 1 second (360 samples) at top level
  json += ",";
  appendEcgSamplesJSON(json, ECG_SAMPLE_RATE);  // 1 second window

  json += "}";
  return json;
}


// ============================================================================
// MAIN LOOP
// ============================================================================
void loop() {
  unsigned long now = millis();

  // Update SpO2 continuously
  updateSpO2();

  // Update temperature periodically
  updateTemperature();

  // Send JSON every second
  if (now - lastDataSend >= SEND_INTERVAL) {
    lastDataSend = now;
    String jsonData = readSensorsJSON();
    Serial.println(jsonData);
  }

  delay(5);
}
