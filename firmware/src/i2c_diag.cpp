// Standalone I2C wiring diagnostic for the BME280 on GPIO 41/42 (PlatformIO env `i2c-diag`).
// Every 3 s: checks each pin for an external pull-up or a short, checks whether 41 and 42 are
// shorted together, then scans the bus with SDA/SCL as wired (41/42) and swapped (42/41).
#include <Arduino.h>
#include <Wire.h>

namespace {

constexpr int PIN_A = 41;  // Expected SDA.
constexpr int PIN_B = 42;  // Expected SCL.
constexpr uint32_t CYCLE_MS = 3000;

// Reads a pin with the internal pull-down (~45k) and then the internal pull-up enabled.
// A module's pull-up (usually 4.7k-10k) wins over the pull-down, so HIGH/HIGH means "pulled up".
void check_pin(int pin) {
    pinMode(pin, INPUT_PULLDOWN);
    delay(5);
    const int with_pulldown = digitalRead(pin);
    pinMode(pin, INPUT_PULLUP);
    delay(5);
    const int with_pullup = digitalRead(pin);
    pinMode(pin, INPUT);

    const char *verdict = "?";
    if (with_pulldown == HIGH && with_pullup == HIGH) {
        verdict = "external pull-up present (module powered and connected)";
    } else if (with_pulldown == LOW && with_pullup == HIGH) {
        verdict = "floating: nothing pulls it up (no module, no power, or bad contact)";
    } else if (with_pulldown == LOW && with_pullup == LOW) {
        verdict = "held LOW: shorted to GND or a device is holding the line";
    } else {
        verdict = "inconsistent reading";
    }
    Serial.printf("  GPIO %d: pulldown=%d pullup=%d -> %s\n", pin, with_pulldown, with_pullup, verdict);
}

// Drives one pin and watches the other through a weak opposite pull: if it follows, they are shorted.
void check_short(int out_pin, int in_pin) {
    pinMode(out_pin, OUTPUT);
    digitalWrite(out_pin, HIGH);
    pinMode(in_pin, INPUT_PULLDOWN);
    delay(5);
    const int follows_high = digitalRead(in_pin);
    digitalWrite(out_pin, LOW);
    pinMode(in_pin, INPUT_PULLUP);
    delay(5);
    const int follows_low = digitalRead(in_pin) == LOW;
    pinMode(out_pin, INPUT);
    pinMode(in_pin, INPUT);
    Serial.printf("  GPIO %d <-> %d short: %s\n", out_pin, in_pin,
                  (follows_high && follows_low) ? "YES (pins are connected together!)" : "no");
}

void scan(int sda, int scl) {
    Serial.printf("  Scan SDA=%d SCL=%d: ", sda, scl);
    if (!Wire.begin(sda, scl, 100000)) {
        Serial.println("Wire.begin failed");
        return;
    }
    int found = 0;      // Devices that ACKed.
    int timeouts = 0;   // endTransmission() == 5: bus stuck or SCL held low.
    for (uint8_t addr = 1; addr < 127; ++addr) {
        Wire.beginTransmission(addr);
        const uint8_t err = Wire.endTransmission();
        if (err == 0) {
            Serial.printf("0x%02X ", addr);
            ++found;
        } else if (err == 5) {
            ++timeouts;
        }
    }
    Wire.end();
    if (found == 0) {
        Serial.print("nothing");
    }
    if (timeouts > 0) {
        Serial.printf(" (%d bus timeouts: a line is stuck LOW)", timeouts);
    }
    Serial.println(found > 0 && (sda != PIN_A) ? "  <- SDA/SCL ARE SWAPPED" : "");
}

// Reads n registers from addr starting at reg; returns false on any bus error or short read.
bool read_regs(uint8_t addr, uint8_t reg, uint8_t *out, uint8_t n) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    if (Wire.endTransmission(false) != 0 || Wire.requestFrom(addr, n) != n) return false;
    for (uint8_t i = 0; i < n; ++i) out[i] = Wire.read();
    return true;
}

bool write_reg(uint8_t addr, uint8_t reg, uint8_t value) {
    Wire.beginTransmission(addr);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

// Takes one forced-mode measurement without any library and prints the raw ADC bytes and the
// temperature from Bosch's datasheet formula. cal holds calibration registers 0x88..0xA1.
void raw_measure(uint8_t addr, const uint8_t *cal) {
    const bool w1 = write_reg(addr, 0xF2, 0x01);  // Humidity oversampling x1 (applies on next ctrl_meas write).
    uint8_t hum_before = 0xEE;  // ctrl_hum before starting the measurement: should read 0x01.
    read_regs(addr, 0xF2, &hum_before, 1);
    const bool w2 = write_reg(addr, 0xF4, 0x25);  // Temp x1, pressure x1, forced mode.
    // Brownout check: a chip that resets while measuring loses ctrl_hum (back to 0x00) or stops answering.
    int fails = 0;              // Failed reads during the 15 ms measurement window.
    int reset_at_ms = -1;       // First ms where ctrl_hum read back 0x00.
    for (int ms = 0; ms < 15; ++ms) {
        uint8_t h = 0xEE;
        if (!read_regs(addr, 0xF2, &h, 1)) ++fails;
        else if (h == 0x00 && reset_at_ms < 0) reset_at_ms = ms;
        delay(1);
    }
    Serial.printf("  Brownout check: ctrl_hum before=0x%02X, failed reads while measuring=%d/15, %s\n",
                  hum_before, fails,
                  reset_at_ms >= 0 ? "ctrl_hum WIPED -> chip reset while measuring (weak VCC/GND)"
                                   : "settings kept");
    uint8_t ctrl_meas = 0;
    uint8_t d[8] = {};  // 0xF7..0xFE: press[3], temp[3], hum[2].
    const bool r1 = read_regs(addr, 0xF4, &ctrl_meas, 1);
    const bool r2 = read_regs(addr, 0xF7, d, sizeof(d));
    Serial.printf("  Raw measure: writes %s, ctrl_meas readback=0x%02X (expect 0x24 after forced run), "
                  "data %s = %02X %02X %02X | %02X %02X %02X | %02X %02X\n",
                  (w1 && w2) ? "ok" : "FAILED", ctrl_meas, (r1 && r2) ? "ok" : "FAILED",
                  d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
    const int32_t adc_t = (int32_t(d[3]) << 12) | (int32_t(d[4]) << 4) | (d[5] >> 4);
    const int32_t t1 = cal[0] | (cal[1] << 8);                          // dig_T1 (unsigned).
    const int32_t t2 = int16_t(cal[2] | (cal[3] << 8));                // dig_T2.
    const int32_t t3 = int16_t(cal[4] | (cal[5] << 8));                // dig_T3.
    const int32_t v1 = ((((adc_t >> 3) - (t1 << 1))) * t2) >> 11;
    const int32_t v2 = (((((adc_t >> 4) - t1) * ((adc_t >> 4) - t1)) >> 12) * t3) >> 14;
    Serial.printf("  adc_T=0x%05lX -> %.2f C (0x80000 = not measured, 0xFFFFF = bus reads all 1s)\n",
                  static_cast<unsigned long>(adc_t), ((v1 + v2) * 5 + 128) / 256 / 100.0f);
}

// Repeats the Adafruit library's default setup (normal mode, x16 oversampling on all three, the
// highest-current setting) for 2 s without the library: counts failed reads and lost settings.
void normal_mode_test(uint8_t addr) {
    write_reg(addr, 0xF4, 0x00);  // Sleep before configuring, as the library does.
    write_reg(addr, 0xF2, 0x05);  // ctrl_hum: humidity x16.
    write_reg(addr, 0xF5, 0x00);  // config: 0.5 ms standby, no filter.
    write_reg(addr, 0xF4, 0xB7);  // ctrl_meas: temp x16, pressure x16, normal mode.
    int fails = 0;         // Failed reads.
    int lost = 0;          // Reads where ctrl_meas was no longer 0xB7 (chip reset).
    int ok = 0;            // Good reads.
    uint8_t last[3] = {};  // Last temperature bytes 0xFA..0xFC.
    int lost_value = -1;   // ctrl_meas the first time it was wrong (0x00 = power-on reset).
    for (int i = 0; i < 100; ++i) {
        uint8_t meas = 0;
        uint8_t t[3];
        if (!read_regs(addr, 0xF4, &meas, 1) || !read_regs(addr, 0xFA, t, 3)) {
            ++fails;
        } else if (meas != 0xB7) {
            if (lost_value < 0) lost_value = meas;
            ++lost;
        } else {
            ++ok;
            memcpy(last, t, 3);
        }
        delay(20);
    }
    write_reg(addr, 0xF4, 0x00);  // Back to sleep.
    Serial.printf("  Normal mode x16 for 2 s: good=%d failed reads=%d settings lost=%d (ctrl_meas became 0x%02X), "
                  "last temp bytes %02X %02X %02X -> %s\n", ok, fails, lost, lost_value & 0xFF, last[0], last[1], last[2],
                  (fails || lost) ? "FAILS UNDER LOAD (check VCC/GND contact)" : "stable");
}

// Reads the BME280 chip ID and the fixed calibration block many times: on a healthy bus every read
// succeeds and every copy is identical. Errors or differing copies mean a bad contact or noise.
void reliability_test(uint8_t addr) {
    constexpr int ROUNDS = 50;
    uint8_t ref[26];  // First good copy of calibration registers 0x88..0xA1.
    uint8_t cur[26];
    uint8_t id = 0;
    int errors = 0;    // Reads that failed on the bus.
    int bad_ids = 0;   // Chip ID reads that were not 0x60.
    int mismatch = 0;  // Calibration copies that differ from the first one.
    bool have_ref = false;
    Wire.begin(PIN_A, PIN_B, 100000);
    for (int r = 0; r < ROUNDS; ++r) {
        if (!read_regs(addr, 0xD0, &id, 1)) { ++errors; continue; }
        if (id != 0x60) ++bad_ids;
        if (!read_regs(addr, 0x88, cur, sizeof(cur))) { ++errors; continue; }
        if (!have_ref) { memcpy(ref, cur, sizeof(ref)); have_ref = true; }
        else if (memcmp(ref, cur, sizeof(ref)) != 0) ++mismatch;
    }
    uint8_t ctrl[4] = {};  // 0xF2 ctrl_hum, 0xF3 status, 0xF4 ctrl_meas, 0xF5 config.
    const bool ctrl_ok = read_regs(addr, 0xF2, ctrl, sizeof(ctrl));
    if (have_ref) raw_measure(addr, ref);
    normal_mode_test(addr);
    Wire.end();
    Serial.printf("  Reliability @0x%02X over %d rounds: bus errors=%d, wrong chip IDs=%d, "
                  "calibration mismatches=%d -> %s\n", addr, ROUNDS, errors, bad_ids, mismatch,
                  (errors || bad_ids || mismatch) ? "UNRELIABLE CONNECTION" : "reliable");
    if (have_ref) {
        Serial.printf("  dig_T1=%u dig_T2=%d dig_P1=%u (typical: ~27000-28500, ~26000-27000, ~36000-38500)\n",
                      ref[0] | (ref[1] << 8), static_cast<int16_t>(ref[2] | (ref[3] << 8)),
                      ref[6] | (ref[7] << 8));
    }
    if (ctrl_ok) {
        Serial.printf("  ctrl_hum=0x%02X status=0x%02X ctrl_meas=0x%02X config=0x%02X\n",
                      ctrl[0], ctrl[1], ctrl[2], ctrl[3]);
    }
}

// Pulls both lines down at the same time, so neither can power the module through its I2C pins.
// The module's pull-ups then read HIGH only if its VCC pin is really connected to 3V3.
void vcc_check() {
    pinMode(PIN_A, INPUT_PULLDOWN);
    pinMode(PIN_B, INPUT_PULLDOWN);
    delay(50);  // Let any leaked charge on the module's supply drain away.
    const int a = digitalRead(PIN_A);
    const int b = digitalRead(PIN_B);
    pinMode(PIN_A, INPUT);
    pinMode(PIN_B, INPUT);
    Serial.printf("  VCC check (both lines pulled down): GPIO %d=%d GPIO %d=%d -> %s\n", PIN_A, a, PIN_B, b,
                  (a && b) ? "module VCC is connected"
                           : "module pull-ups have NO POWER: VCC not connected, the chip runs on leakage through SDA/SCL");
}

}  // namespace

void setup() {
    Serial.begin(SERIAL_BAUD);
    const uint32_t start_ms = millis();
    while (!Serial && (millis() - start_ms) < 3000) {
        delay(10);
    }
    Serial.println("\n=== I2C wiring diagnostic (GPIO 41 / 42) ===");
}

void loop() {
    static uint32_t cycle = 0;
    Serial.printf("--- cycle %lu ---\n", static_cast<unsigned long>(++cycle));
    vcc_check();
    check_pin(PIN_A);
    check_pin(PIN_B);
    check_short(PIN_A, PIN_B);
    scan(PIN_A, PIN_B);
    scan(PIN_B, PIN_A);
    reliability_test(0x76);
    delay(CYCLE_MS);
}
