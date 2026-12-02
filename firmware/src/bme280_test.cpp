// Standalone BME280 test firmware on Wire (I2C0: GPIO 41 SDA, GPIO 42 SCL by default; see BME_SDA/BME_SCL).
// Initializes the OV2640 camera once at startup to verify there is no I2C/pin conflict
// (esp32-camera uses I2C1 for SCCB in this Arduino/ESP-IDF build, leaving I2C0/Wire free).
#include <Arduino.h>
#include <Wire.h>

// Avoid global typedef collision: both esp32-camera (C header) and Adafruit_Sensor define sensor_t.
#define sensor_t cam_sensor_t
#include "camera/camera.h"
#undef sensor_t

#include <Adafruit_BME280.h>

namespace {

// Override at build time to test a swapped wiring, e.g. PLATFORMIO_BUILD_FLAGS="-DBME_SDA=42 -DBME_SCL=41".
#ifndef BME_SDA
#define BME_SDA 41
#endif
#ifndef BME_SCL
#define BME_SCL 42
#endif
#ifndef BME_TEST_CAMERA
#define BME_TEST_CAMERA 1  // 0 = skip the camera, to compare the sensor with and without it.
#endif
constexpr int BME_SDA_PIN = BME_SDA;
constexpr int BME_SCL_PIN = BME_SCL;
constexpr float SEA_LEVEL_HPA = 1013.25f;
constexpr uint32_t READ_INTERVAL_MS = 2000;

Adafruit_BME280 g_bme;
uint8_t g_bme_addr = 0x76;  // Address the sensor answered on.
bool g_bme_ok = false;

void scan_i2c_bus(TwoWire &bus) {
    Serial.printf("Scanning Wire (I2C0, SDA=%d, SCL=%d)...\n", BME_SDA_PIN, BME_SCL_PIN);
    int found = 0;
    for (uint8_t addr = 1; addr < 127; ++addr) {
        bus.beginTransmission(addr);
        if (bus.endTransmission() == 0) {
            Serial.printf("  Found I2C device at 0x%02X\n", addr);
            ++found;
        }
    }
    if (found == 0) {
        Serial.println("  No I2C devices found on Wire.");
    }
}

// Reads the chip ID register (0xD0): 0x60 = BME280, 0x58 = BMP280 (no humidity), 0x61 = BME680.
void print_chip_id(TwoWire &bus, uint8_t addr) {
    bus.beginTransmission(addr);
    bus.write(0xD0);
    if (bus.endTransmission(false) != 0 || bus.requestFrom(addr, static_cast<uint8_t>(1)) != 1) {
        return;  // Nothing at this address.
    }
    const uint8_t id = bus.read();
    const char *name = id == 0x60 ? "BME280" : id == 0x58 ? "BMP280 (no humidity)"
                     : id == 0x61 ? "BME680" : (id >= 0x56 && id <= 0x57) ? "BMP280 sample" : "unknown";
    Serial.printf("  Chip ID at 0x%02X: 0x%02X -> %s\n", addr, id, name);
}

bool init_bme280() {
    if (!Wire.begin(BME_SDA_PIN, BME_SCL_PIN)) {
        Serial.printf("Wire.begin(%d, %d) failed!\n", BME_SDA_PIN, BME_SCL_PIN);
        return false;
    }
    // The first transfer after the bus starts (or after idling) gets no ACK; probe until the chip answers,
    // otherwise the library's own address check fails and begin() returns false.
    for (int i = 0; i < 5; ++i) {
        Wire.beginTransmission(0x76);
        if (Wire.endTransmission() == 0) break;
        delay(2);
    }
    for (const uint8_t addr : {static_cast<uint8_t>(0x76), static_cast<uint8_t>(0x77)}) {
        if (g_bme.begin(addr, &Wire)) {
            // Forced mode with x1 oversampling: one short measurement per read. With the library default
            // (normal mode, x16) this module lost its settings and returned stale or 0x80000 raw values.
            g_bme_addr = addr;
            g_bme.setSampling(Adafruit_BME280::MODE_FORCED, Adafruit_BME280::SAMPLING_X1,
                              Adafruit_BME280::SAMPLING_X1, Adafruit_BME280::SAMPLING_X1,
                              Adafruit_BME280::FILTER_OFF);
            Serial.printf("BME280 OK at 0x%02X (Wire / I2C0, forced mode x1).\n", addr);
            return true;
        }
    }
    Serial.printf("BME280 not found at 0x76 or 0x77 (library read chip ID 0x%02X; 0x00 = no ACK).\n",
                  static_cast<unsigned>(g_bme.sensorID()));
    print_chip_id(Wire, 0x76);
    print_chip_id(Wire, 0x77);
    scan_i2c_bus(Wire);
    return false;
}

}  // namespace

void setup() {
    Serial.begin(SERIAL_BAUD);
    // Wait briefly so native USB CDC connects before printing startup status.
    const uint32_t start_ms = millis();
    while (!Serial && (millis() - start_ms) < 3000) {
        delay(10);
    }

    Serial.printf("\n=== ESP32-S3-CAM + BME280 Conflict & Sensor Test (SDA=%d, SCL=%d) ===\n", BME_SDA_PIN, BME_SCL_PIN);

#if BME_TEST_CAMERA
    const bool cam_ok = headcount::init_camera();
    Serial.printf("Camera init (I2C1/SCCB): %s\n", cam_ok ? "OK" : "FAILED");
#else
    Serial.println("Camera skipped (BME_TEST_CAMERA=0).");
#endif

    g_bme_ok = init_bme280();
    if (!g_bme_ok) {
        Serial.printf("Check wiring (SDA=%d, SCL=%d, VCC, GND) and power rail.\n", BME_SDA_PIN, BME_SCL_PIN);
    }
}

void loop() {
    if (!g_bme_ok) {
        delay(READ_INTERVAL_MS);
        g_bme_ok = init_bme280();
        return;
    }

    // This module has lost its settings between reads (ctrl_meas read back 0x00, status 0x01 = reloading
    // NVM), which points to a weak VCC/GND contact. Workaround: count those resets and re-apply the settings
    // right before every forced measurement. Calibration lives in NVM, so it survives a reset.
    static uint32_t s_reads = 0;
    static uint32_t s_resets = 0;
    ++s_reads;
    uint8_t ctrl_meas = 0xFF;
    Wire.beginTransmission(g_bme_addr);
    Wire.write(0xF4);
    if (Wire.endTransmission(false) == 0 && Wire.requestFrom(g_bme_addr, static_cast<uint8_t>(1)) == 1) {
        ctrl_meas = Wire.read();
    }
    if (ctrl_meas == 0x00) ++s_resets;  // We leave 0x24 (x1/x1, sleep) after each measurement.
    delay(5);  // Let a just-reset chip finish loading its NVM (status bit 0).
    g_bme.setSampling(Adafruit_BME280::MODE_FORCED, Adafruit_BME280::SAMPLING_X1, Adafruit_BME280::SAMPLING_X1,
                      Adafruit_BME280::SAMPLING_X1, Adafruit_BME280::FILTER_OFF);
    if (!g_bme.takeForcedMeasurement()) {
        Serial.println("Forced measurement failed; re-initializing BME280.");
        g_bme_ok = false;
        return;
    }
    const float temp_c = g_bme.readTemperature();
    const float hum_pct = g_bme.readHumidity();
    const float press_hpa = g_bme.readPressure() / 100.0f;
    const float alt_m = g_bme.readAltitude(SEA_LEVEL_HPA);

    Serial.printf(
        "Temp: %.2f C | Humidity: %.2f %% | Pressure: %.2f hPa | Altitude: %.2f m | chip resets: %lu/%lu\n",
        temp_c, hum_pct, press_hpa, alt_m, static_cast<unsigned long>(s_resets), static_cast<unsigned long>(s_reads));
    // Out-of-range values mean the chip reset (power glitch) and lost its settings: set it up again.
    if (temp_c < -40.0f || temp_c > 85.0f || press_hpa < 300.0f || press_hpa > 1100.0f) {
        Serial.println("Reading out of range (chip reset?); re-initializing BME280.");
        g_bme_ok = false;
    }
    delay(READ_INTERVAL_MS);
}
