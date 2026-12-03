// Standalone BME280 calibration dump (PlatformIO env `bme280-calib`), written for the slides.
// Talks to the chip with plain Wire calls (no library) and prints, step by step:
// the chip ID, the factory calibration table (read-only NVM), one forced-mode measurement as raw bytes,
// and the Bosch datasheet integer formulas that turn the raw values into temperature, pressure and humidity.
#include <Arduino.h>
#include <Wire.h>
#include <cmath>

namespace {

#ifndef BME_SDA
#define BME_SDA 41
#endif
#ifndef BME_SCL
#define BME_SCL 42
#endif
constexpr float SEA_LEVEL_HPA = 1013.25f;
constexpr uint32_t REPEAT_MS = 5000;

uint8_t g_addr = 0x76;

struct Calib {
    uint16_t T1;
    int16_t T2, T3;
    uint16_t P1;
    int16_t P2, P3, P4, P5, P6, P7, P8, P9;
    uint8_t H1, H3;
    int16_t H2, H4, H5;
    int8_t H6;
};
Calib g_cal;

bool read_regs(uint8_t reg, uint8_t *buf, size_t n) {
    Wire.beginTransmission(g_addr);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(g_addr, static_cast<uint8_t>(n)) != n) return false;
    for (size_t i = 0; i < n; ++i) buf[i] = Wire.read();
    return true;
}

bool write_reg(uint8_t reg, uint8_t value) {
    Wire.beginTransmission(g_addr);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

void print_hex(const char *label, const uint8_t *buf, size_t n) {
    Serial.printf("%s", label);
    for (size_t i = 0; i < n; ++i) Serial.printf(" %02X", buf[i]);
    Serial.println();
}

bool find_chip() {
    for (int i = 0; i < 5; ++i) {  // The first transfer after the bus starts can NACK on this module.
        Wire.beginTransmission(0x76);
        if (Wire.endTransmission() == 0) break;
        delay(2);
    }
    for (uint8_t addr : {0x76, 0x77}) {
        g_addr = addr;
        uint8_t id = 0;
        if (read_regs(0xD0, &id, 1)) {
            Serial.printf("[ID] addr=0x%02X chip_id=0x%02X (%s)\n", addr, id,
                          id == 0x60 ? "BME280" : id == 0x58 ? "BMP280, no humidity" : "unknown");
            return id == 0x60;
        }
    }
    return false;
}

// The calibration table: factory-trimmed per chip, read-only, copied from NVM after every reset.
bool read_calibration() {
    uint8_t a[26], b[7];
    if (!read_regs(0x88, a, sizeof(a)) || !read_regs(0xE1, b, sizeof(b))) return false;
    print_hex("[CALIB_RAW] 0x88-0xA1:", a, sizeof(a));
    print_hex("[CALIB_RAW] 0xE1-0xE7:", b, sizeof(b));
    auto u16 = [&](int i) { return static_cast<uint16_t>(a[i] | (a[i + 1] << 8)); };
    auto s16 = [&](int i) { return static_cast<int16_t>(u16(i)); };
    g_cal.T1 = u16(0);
    g_cal.T2 = s16(2);
    g_cal.T3 = s16(4);
    g_cal.P1 = u16(6);
    g_cal.P2 = s16(8);
    g_cal.P3 = s16(10);
    g_cal.P4 = s16(12);
    g_cal.P5 = s16(14);
    g_cal.P6 = s16(16);
    g_cal.P7 = s16(18);
    g_cal.P8 = s16(20);
    g_cal.P9 = s16(22);
    g_cal.H1 = a[25];  // 0xA1
    g_cal.H2 = static_cast<int16_t>(b[0] | (b[1] << 8));
    g_cal.H3 = b[2];
    g_cal.H4 = static_cast<int16_t>((static_cast<int8_t>(b[3]) << 4) | (b[4] & 0x0F));
    g_cal.H5 = static_cast<int16_t>((static_cast<int8_t>(b[5]) << 4) | (b[4] >> 4));
    g_cal.H6 = static_cast<int8_t>(b[6]);
    Serial.printf("[CALIB] T1=%u T2=%d T3=%d\n", g_cal.T1, g_cal.T2, g_cal.T3);
    Serial.printf("[CALIB] P1=%u P2=%d P3=%d P4=%d P5=%d P6=%d P7=%d P8=%d P9=%d\n", g_cal.P1, g_cal.P2, g_cal.P3,
                  g_cal.P4, g_cal.P5, g_cal.P6, g_cal.P7, g_cal.P8, g_cal.P9);
    Serial.printf("[CALIB] H1=%u H2=%d H3=%u H4=%d H5=%d H6=%d\n", g_cal.H1, g_cal.H2, g_cal.H3, g_cal.H4, g_cal.H5,
                  g_cal.H6);
    return true;
}

// One forced-mode measurement with x1 oversampling, then the datasheet's integer compensation.
void measure_once() {
    const int64_t t0 = esp_timer_get_time();
    write_reg(0xF2, 0x01);  // ctrl_hum: humidity x1 (takes effect on the next ctrl_meas write).
    write_reg(0xF4, 0x25);  // ctrl_meas: temp x1 (001), pressure x1 (001), forced mode (01).
    const int64_t t_start = esp_timer_get_time();
    uint8_t status = 0x08;
    int polls = 0;
    do {
        read_regs(0xF3, &status, 1);
        ++polls;
    } while ((status & 0x08) && esp_timer_get_time() - t_start < 50000);
    const int64_t t_done = esp_timer_get_time();
    uint8_t d[8];
    if (!read_regs(0xF7, d, sizeof(d))) {
        Serial.println("[ERR] data read failed");
        return;
    }
    const int64_t t_read = esp_timer_get_time();

    const int32_t adc_P = (d[0] << 12) | (d[1] << 4) | (d[2] >> 4);
    const int32_t adc_T = (d[3] << 12) | (d[4] << 4) | (d[5] >> 4);
    const int32_t adc_H = (d[6] << 8) | d[7];
    print_hex("[RAW] 0xF7-0xFE:", d, sizeof(d));
    Serial.printf("[RAW] adc_P=%ld adc_T=%ld adc_H=%ld\n", (long)adc_P, (long)adc_T, (long)adc_H);
    Serial.printf("[TIME] config_us=%lld measuring_us=%lld (polls=%d) burst_read_us=%lld total_us=%lld\n",
                  t_start - t0, t_done - t_start, polls, t_read - t_done, t_read - t0);

    // Temperature (datasheet 4.2.3): also gives t_fine, which pressure and humidity need.
    const int32_t tv1 = ((((adc_T >> 3) - (static_cast<int32_t>(g_cal.T1) << 1))) * g_cal.T2) >> 11;
    const int32_t tv2 = (((((adc_T >> 4) - g_cal.T1) * ((adc_T >> 4) - g_cal.T1)) >> 12) * g_cal.T3) >> 14;
    const int32_t t_fine = tv1 + tv2;
    const int32_t T = (t_fine * 5 + 128) >> 8;  // 0.01 degC
    Serial.printf("[TEMP] var1=%ld var2=%ld t_fine=%ld T=%ld (x0.01 C) = %.2f C\n", (long)tv1, (long)tv2,
                  (long)t_fine, (long)T, T / 100.0f);

    // Pressure (64-bit version): result in Pa as Q24.8.
    int64_t pv1 = static_cast<int64_t>(t_fine) - 128000;
    int64_t pv2 = pv1 * pv1 * g_cal.P6;
    pv2 = pv2 + ((pv1 * g_cal.P5) << 17);
    pv2 = pv2 + (static_cast<int64_t>(g_cal.P4) << 35);
    pv1 = ((pv1 * pv1 * g_cal.P3) >> 8) + ((pv1 * g_cal.P2) << 12);
    pv1 = ((static_cast<int64_t>(1) << 47) + pv1) * g_cal.P1 >> 33;
    uint32_t P_q248 = 0;
    if (pv1 != 0) {
        int64_t p = 1048576 - adc_P;
        p = (((p << 31) - pv2) * 3125) / pv1;
        const int64_t v1 = (static_cast<int64_t>(g_cal.P9) * (p >> 13) * (p >> 13)) >> 25;
        const int64_t v2 = (static_cast<int64_t>(g_cal.P8) * p) >> 19;
        p = ((p + v1 + v2) >> 8) + (static_cast<int64_t>(g_cal.P7) << 4);
        P_q248 = static_cast<uint32_t>(p);
    }
    const float P_hpa = P_q248 / 256.0f / 100.0f;
    Serial.printf("[PRES] P=%lu (Pa x256) = %.2f hPa\n", (unsigned long)P_q248, P_hpa);

    // Humidity: result in %RH as Q22.10.
    int32_t h = t_fine - 76800;
    h = (((((adc_H << 14) - (static_cast<int32_t>(g_cal.H4) << 20) - (static_cast<int32_t>(g_cal.H5) * h)) +
           16384) >> 15) *
         (((((((h * g_cal.H6) >> 10) * (((h * static_cast<int32_t>(g_cal.H3)) >> 11) + 32768)) >> 10) + 2097152) *
               g_cal.H2 +
           8192) >>
          14));
    h = h - (((((h >> 15) * (h >> 15)) >> 7) * static_cast<int32_t>(g_cal.H1)) >> 4);
    h = h < 0 ? 0 : h;
    h = h > 419430400 ? 419430400 : h;
    const uint32_t H_q2210 = static_cast<uint32_t>(h >> 12);
    Serial.printf("[HUM] H=%lu (%%RH x1024) = %.2f %%RH\n", (unsigned long)H_q2210, H_q2210 / 1024.0f);

    const float alt = 44330.0f * (1.0f - powf(P_hpa / SEA_LEVEL_HPA, 0.1903f));
    Serial.printf("[ALT] %.1f m (sea level %.2f hPa)\n", alt, SEA_LEVEL_HPA);
    Serial.println("[END]");
}

}  // namespace

void setup() {
    Serial.begin(115200);
    const uint32_t start = millis();
    while (!Serial && millis() - start < 2500) delay(10);
    delay(500);
    Wire.begin(BME_SDA, BME_SCL);
}

void loop() {
    // The table is read again every time: it never changes, and a monitor opened late still sees it.
    Serial.printf("[BUS] SDA=%d SCL=%d clock=%lu Hz\n", BME_SDA, BME_SCL, (unsigned long)Wire.getClock());
    if (!find_chip() || !read_calibration()) {
        Serial.println("[ERR] BME280 not found");
    } else {
        measure_once();
    }
    delay(REPEAT_MS);
}
