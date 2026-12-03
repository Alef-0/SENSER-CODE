// Standalone OV2640 format comparison (PlatformIO env `camera-format-test`), written for the slides.
// Captures 1280x1024 frames as JPEG and as raw RGB565 at different XCLK clocks, and prints the size of each
// frame and how long the capture took (same timing as the firmware: free the old buffer, then wait for a new one).
// Image contents are never sent, only sizes and times. Each boot tests one setup, then restarts into the next,
// because starting the camera again without a restart often fails (the probe reports "not supported").
// The camera has no reset pin, so a setup that follows a raw RGB565 run can still fail: power-cycle the board.
#include <Arduino.h>

#include "camera/camera_pins.h"
#include "esp_camera.h"
#include "esp_timer.h"

namespace {

struct Setup {
    const char *name;
    pixformat_t format;
    int xclk_hz;
};

constexpr Setup SETUPS[] = {
    {"JPEG q12 @ 20 MHz", PIXFORMAT_JPEG, 20000000},
    {"RGB565 @ 20 MHz", PIXFORMAT_RGB565, 20000000},
    {"RGB565 @ 10 MHz", PIXFORMAT_RGB565, 10000000},
};
constexpr int FRAMES = 6;
constexpr int SETUP_COUNT = sizeof(SETUPS) / sizeof(SETUPS[0]);
RTC_NOINIT_ATTR int g_next_setup;  // Kept across esp_restart().

bool start_camera(const Setup &s) {
    camera_config_t cfg = {};
    cfg.pin_pwdn = headcount::CAM_PIN_PWDN;
    cfg.pin_reset = headcount::CAM_PIN_RESET;
    cfg.pin_xclk = headcount::CAM_PIN_XCLK;
    cfg.pin_sccb_sda = headcount::CAM_PIN_SIOD;
    cfg.pin_sccb_scl = headcount::CAM_PIN_SIOC;
    cfg.pin_d7 = headcount::CAM_PIN_Y9;
    cfg.pin_d6 = headcount::CAM_PIN_Y8;
    cfg.pin_d5 = headcount::CAM_PIN_Y7;
    cfg.pin_d4 = headcount::CAM_PIN_Y6;
    cfg.pin_d3 = headcount::CAM_PIN_Y5;
    cfg.pin_d2 = headcount::CAM_PIN_Y4;
    cfg.pin_d1 = headcount::CAM_PIN_Y3;
    cfg.pin_d0 = headcount::CAM_PIN_Y2;
    cfg.pin_vsync = headcount::CAM_PIN_VSYNC;
    cfg.pin_href = headcount::CAM_PIN_HREF;
    cfg.pin_pclk = headcount::CAM_PIN_PCLK;
    cfg.xclk_freq_hz = s.xclk_hz;
    cfg.ledc_timer = LEDC_TIMER_0;
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.pixel_format = s.format;
    cfg.frame_size = FRAMESIZE_SXGA;
    cfg.jpeg_quality = 12;
    cfg.fb_count = 1;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    const esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) Serial.printf("[ERR] %s: esp_camera_init 0x%x\n", s.name, static_cast<unsigned>(err));
    return err == ESP_OK;
}

void run_setup(const Setup &s) {
    if (!start_camera(s)) return;
    for (int i = 0; i < 2; ++i) {  // Let exposure and white balance settle.
        if (camera_fb_t *fb = esp_camera_fb_get()) esp_camera_fb_return(fb);
    }
    for (int i = 0; i < FRAMES; ++i) {
        const int64_t t = esp_timer_get_time();
        camera_fb_t *fb = esp_camera_fb_get();
        const float ms = (esp_timer_get_time() - t) / 1000.0f;
        if (!fb) {
            Serial.printf("[FRAME] %s #%d FAILED after %.0f ms\n", s.name, i, ms);
            continue;
        }
        Serial.printf("[FRAME] %s #%d %ux%u bytes=%u capture_ms=%.0f\n", s.name, i, fb->width, fb->height,
                      static_cast<unsigned>(fb->len), ms);
        esp_camera_fb_return(fb);
    }
}

}  // namespace

void setup() {
    Serial.begin(115200);
    const uint32_t start = millis();
    while (!Serial && millis() - start < 2500) delay(10);
    delay(500);
    if (esp_reset_reason() != ESP_RST_SW || g_next_setup < 0 || g_next_setup >= SETUP_COUNT) g_next_setup = 0;
}

void loop() {
    const int i = g_next_setup;
    Serial.printf("[START] setup %d of %d\n", i + 1, SETUP_COUNT);
    run_setup(SETUPS[i]);
    Serial.printf("[END] free_psram=%u\n", static_cast<unsigned>(ESP.getFreePsram()));
    g_next_setup = (i + 1) % SETUP_COUNT;
    delay(2000);
    esp_restart();
}
