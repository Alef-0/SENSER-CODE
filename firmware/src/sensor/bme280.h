#pragma once

#include <Adafruit_BME280.h>
#include <Arduino.h>
#include <Wire.h>
#include <cmath>
#include <cstdint>

namespace headcount {

#ifndef BME_SDA
#define BME_SDA 41
#endif
#ifndef BME_SCL
#define BME_SCL 42
#endif

struct Bme280Reading {
    bool ok = false;
    float temperature_c = 0.0f;
    float humidity_pct = 0.0f;
    float pressure_hpa = 0.0f;
    float altitude_m = 0.0f;
    uint8_t i2c_addr = 0;
    uint32_t reads = 0;
    uint32_t chip_resets = 0;
};

namespace {

constexpr int BME_SDA_PIN = BME_SDA;
constexpr int BME_SCL_PIN = BME_SCL;
constexpr float BME_SEA_LEVEL_HPA = 1013.25f;

Adafruit_BME280 g_bme;
bool g_bme_wire_started = false;
bool g_bme_ok = false;
uint8_t g_bme_addr = 0x76;
uint32_t g_bme_reads = 0;
uint32_t g_bme_resets = 0;

void configure_bme_forced() {
    g_bme.setSampling(Adafruit_BME280::MODE_FORCED, Adafruit_BME280::SAMPLING_X1, Adafruit_BME280::SAMPLING_X1,
                      Adafruit_BME280::SAMPLING_X1, Adafruit_BME280::FILTER_OFF);
}

}  // namespace

// Initializes the BME280 on Wire (I2C0) using forced mode x1 oversampling.
bool init_bme280() {
    if (!g_bme_wire_started) {
        if (!Wire.begin(BME_SDA_PIN, BME_SCL_PIN)) return false;
        g_bme_wire_started = true;
    }
    // Probe before begin() because the first transfer after idle can NACK on this module.
    for (int i = 0; i < 5; ++i) {
        Wire.beginTransmission(0x76);
        if (Wire.endTransmission() == 0) break;
        delay(2);
    }
    for (const uint8_t addr : {static_cast<uint8_t>(0x76), static_cast<uint8_t>(0x77)}) {
        if (g_bme.begin(addr, &Wire)) {
            g_bme_addr = addr;
            configure_bme_forced();
            g_bme_ok = true;
            return true;
        }
    }
    g_bme_ok = false;
    return false;
}

bool bme280_ok() { return g_bme_ok; }
uint8_t bme280_addr() { return g_bme_addr; }

// Takes one forced-mode BME280 reading, re-applying settings to recover from power-glitch resets.
Bme280Reading read_bme280() {
    Bme280Reading out;
    out.reads = g_bme_reads;
    out.chip_resets = g_bme_resets;
    if (!g_bme_ok && !init_bme280()) return out;

    ++g_bme_reads;
    uint8_t ctrl_meas = 0xFF;
    Wire.beginTransmission(g_bme_addr);
    Wire.write(0xF4);
    if (Wire.endTransmission(false) == 0 && Wire.requestFrom(g_bme_addr, static_cast<uint8_t>(1)) == 1) {
        ctrl_meas = Wire.read();
    }
    if (ctrl_meas == 0x00) ++g_bme_resets;

    delay(5);  // Allow NVM reload if the chip just reset.
    configure_bme_forced();
    if (!g_bme.takeForcedMeasurement()) {
        g_bme_ok = false;
        out.reads = g_bme_reads;
        out.chip_resets = g_bme_resets;
        return out;
    }

    const float temp_c = g_bme.readTemperature();
    const float hum_pct = g_bme.readHumidity();
    const float press_hpa = g_bme.readPressure() / 100.0f;
    const float alt_m = g_bme.readAltitude(BME_SEA_LEVEL_HPA);

    const bool valid = std::isfinite(temp_c) && std::isfinite(hum_pct) && std::isfinite(press_hpa) &&
                       temp_c >= -40.0f && temp_c <= 85.0f && press_hpa >= 300.0f && press_hpa <= 1100.0f;
    if (!valid) {
        g_bme_ok = false;
        out.reads = g_bme_reads;
        out.chip_resets = g_bme_resets;
        return out;
    }

    out.ok = true;
    out.temperature_c = temp_c;
    out.humidity_pct = hum_pct;
    out.pressure_hpa = press_hpa;
    out.altitude_m = alt_m;
    out.i2c_addr = g_bme_addr;
    out.reads = g_bme_reads;
    out.chip_resets = g_bme_resets;
    return out;
}

}  // namespace headcount
