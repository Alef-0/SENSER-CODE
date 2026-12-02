// Standalone continuity tester (PlatformIO env `continuity`): a multimeter beep mode for the free GPIOs.
// Touch a wire between two probe pins, or between a probe pin and GND, and the connection is printed
// over USB serial and the RGB LED turns green. Camera, USB, flash/PSRAM and RGB LED pins are never probed.
#include <Arduino.h>
#include <driver/gpio.h>

namespace {

// Free header pins on the ESP32-S3-CAM N16R8. GPIO 0 is the BOOT button (self-test: press it -> "GPIO 0 -- GND").
constexpr int PINS[] = {0, 1, 2, 14, 21, 38, 39, 40, 41, 42, 43, 44, 47};
constexpr int N = sizeof(PINS) / sizeof(PINS[0]);
constexpr uint8_t LED_ON = 16;           // Same dim level as the main firmware.
constexpr uint32_t SCAN_MS = 20;         // About 50 scans per second.
constexpr int STABLE_SCANS = 2;          // Scans a new state must last before it is printed (debounce).
constexpr uint32_t HEARTBEAT_MS = 10000; // Reprint the state this often even without changes.

struct State {
    bool gnd[N];      // Pin reads LOW with its pull-up on: touching GND.
    bool high[N];     // Pin reads HIGH with its pull-down on: touching 3V3 or an external pull-up.
    bool link[N][N];  // link[i][j]: driving pin i LOW pulls pin j LOW.
    bool operator==(const State &o) const { return memcmp(this, &o, sizeof(State)) == 0; }
};

void set_all(uint8_t mode) {
    for (int i = 0; i < N; ++i) pinMode(PINS[i], mode);
}

State scan() {
    State s{};
    set_all(INPUT_PULLDOWN);
    delayMicroseconds(2000);
    for (int i = 0; i < N; ++i) s.high[i] = digitalRead(PINS[i]) == HIGH;

    set_all(INPUT_PULLUP);
    delayMicroseconds(2000);
    for (int i = 0; i < N; ++i) s.gnd[i] = digitalRead(PINS[i]) == LOW;

    for (int i = 0; i < N; ++i) {
        if (s.gnd[i]) continue;  // Already LOW, cannot drive a signal through it.
        pinMode(PINS[i], OUTPUT);
        // Weakest drive and only ~50 us per scan, so even a pin touching 3V3 is never stressed.
        gpio_set_drive_capability(static_cast<gpio_num_t>(PINS[i]), GPIO_DRIVE_CAP_0);
        digitalWrite(PINS[i], LOW);
        delayMicroseconds(50);
        for (int j = 0; j < N; ++j) {
            if (j != i && !s.gnd[j] && digitalRead(PINS[j]) == LOW) {
                s.link[i][j] = s.link[j][i] = true;
            }
        }
        pinMode(PINS[i], INPUT_PULLUP);
        delayMicroseconds(50);
    }
    set_all(INPUT);
    return s;
}

// True when the state shows something the user made: a pin-to-pin link or a pin touching GND.
bool has_contact(const State &s) {
    for (int i = 0; i < N; ++i) {
        if (s.gnd[i]) return true;
        for (int j = i + 1; j < N; ++j) if (s.link[i][j]) return true;
    }
    return false;
}

void print_state(const State &s, const char *tag) {
    Serial.printf("[%7.2f s] %s ", millis() / 1000.0f, tag);
    bool any = false;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            if (s.link[i][j]) {
                Serial.printf("| GPIO %d -- GPIO %d ", PINS[i], PINS[j]);
                any = true;
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        if (s.gnd[i]) {
            Serial.printf("| GPIO %d -- GND ", PINS[i]);
            any = true;
        }
    }
    if (!any) Serial.print("| no continuity ");
    Serial.print("|| HIGH (3V3 or pull-up):");
    bool any_high = false;
    for (int i = 0; i < N; ++i) {
        if (s.high[i]) {
            Serial.printf(" %d", PINS[i]);
            any_high = true;
        }
    }
    Serial.println(any_high ? "" : " none");
}

State g_shown{};        // Last printed state.
State g_candidate{};    // State waiting to pass the debounce.
int g_candidate_count = 0;
uint32_t g_last_print_ms = 0;

}  // namespace

void setup() {
    Serial.begin(SERIAL_BAUD);
    const uint32_t start_ms = millis();
    while (!Serial && (millis() - start_ms) < 3000) delay(10);
    rgbLedWrite(RGB_BUILTIN, 0, 0, 0);

    Serial.println("\n=== Continuity tester ===");
    Serial.print("Probe pins:");
    for (int i = 0; i < N; ++i) Serial.printf(" %d", PINS[i]);
    Serial.println("\nTouch a wire between two probe pins, or a probe pin and GND. LED turns green on contact.");
    Serial.println("Self-test: press BOOT -> 'GPIO 0 -- GND'.");
    g_shown = scan();
    print_state(g_shown, "start ");
    g_last_print_ms = millis();
}

void loop() {
    const State s = scan();
    if (s == g_shown) {
        g_candidate_count = 0;
    } else if (s == g_candidate) {
        if (++g_candidate_count >= STABLE_SCANS) {
            g_shown = s;
            g_candidate_count = 0;
            print_state(g_shown, "change");
            g_last_print_ms = millis();
        }
    } else {
        g_candidate = s;
        g_candidate_count = 1;
    }
    rgbLedWrite(RGB_BUILTIN, 0, has_contact(g_shown) ? LED_ON : 0, 0);

    if (millis() - g_last_print_ms >= HEARTBEAT_MS) {
        print_state(g_shown, "now   ");
        g_last_print_ms = millis();
    }
    delay(SCAN_MS);
}
