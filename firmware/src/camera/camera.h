#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

#include "camera/camera_pins.h"
#include "camera/jpeg_decoder.h"
#include "core/app_config.h"
#include "core/timing.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

namespace headcount {

constexpr int CAM_SXGA_W = 1280;
constexpr int CAM_SXGA_H = 1024;
constexpr int CAM_XCLK_HZ = 20000000;

struct CaptureTiming {
    float wait_ms = 0.0f;        // Time spent waiting for the frame.
    float background_ms = 0.0f;  // Time the capture itself took (equal to wait_ms if not overlapped).
    bool overlapped = false;     // True if the frame was captured in the background.
};

namespace {

constexpr int CAM_DEFAULT_JPEG_Q = 12;
constexpr uint32_t CAPTURE_TIMEOUT_MS = 5000;

bool g_cam_ok = false;
int g_cam_jpeg_q = CAM_DEFAULT_JPEG_Q;
std::string g_cam_err;
uint8_t *g_jpeg_copy = nullptr;  // Continuous mode only: the driver reuses its buffers, so frames are copied.
size_t g_jpeg_copy_cap = 262144;
const uint8_t *g_jpeg = nullptr;  // The last frame: g_jpeg_copy, or on demand the driver's held buffer.
size_t g_jpeg_len = 0;

SemaphoreHandle_t g_cap_start_sem = nullptr;
SemaphoreHandle_t g_cap_done_sem = nullptr;
bool g_cap_inflight = false;  // Set on trigger; cleared by the same task after taking g_cap_done_sem.
camera_fb_t *g_next_fb = nullptr;  // Owned by the capture task while g_cap_inflight is set.
float g_next_cap_ms = 0.0f;
camera_fb_t *g_held_fb = nullptr;  // On demand only: the driver cannot capture while its only buffer is held.

// Waits for a frame. On demand, this frees the held buffer first, so the frame is always a new one.
camera_fb_t *grab_frame() {
    if (!CONTINUOUS_CAPTURE) {
        // After a failed capture nothing is held, so an old frame may be waiting.
        if (!g_held_fb && esp_camera_available_frames()) g_held_fb = esp_camera_fb_get();
        if (g_held_fb) esp_camera_fb_return(std::exchange(g_held_fb, nullptr));
    }
    return esp_camera_fb_get();
}

// Call when done with a frame. On demand, it is held until the next grab_frame().
void release_frame(camera_fb_t *fb) {
    if (CONTINUOUS_CAPTURE) {
        esp_camera_fb_return(fb);
    } else {
        g_held_fb = fb;
    }
}

void capture_task_fn(void *) {
    while (true) {
        xSemaphoreTake(g_cap_start_sem, portMAX_DELAY);
        int64_t t = esp_timer_get_time();
        g_next_fb = esp_camera_fb_get();
        g_next_cap_ms = lap_ms(t);
        xSemaphoreGive(g_cap_done_sem);
    }
}

// Returns false if the background capture is still running after the timeout.
bool wait_inflight_capture(float &wait_ms) {
    if (!g_cap_inflight) return true;
    int64_t t = esp_timer_get_time();
    const bool done = xSemaphoreTake(g_cap_done_sem, pdMS_TO_TICKS(CAPTURE_TIMEOUT_MS)) == pdTRUE;
    wait_ms += lap_ms(t);
    if (done) g_cap_inflight = false;
    return done;
}

// Makes the frame available through jpeg_data(), then releases it. On demand, release_frame() holds the buffer
// until the next grab_frame(), so it is used without a copy. In continuous mode it is copied into g_jpeg_copy,
// which grows if needed.
bool keep_jpeg(camera_fb_t *fb) {
    bool ok = fb->buf && fb->len > 0;
    if (ok && !CONTINUOUS_CAPTURE) {
        g_jpeg = fb->buf;
        g_jpeg_len = fb->len;
    } else if (ok) {
        if (fb->len > g_jpeg_copy_cap) {
            void *grown = heap_caps_realloc(g_jpeg_copy, fb->len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            if (grown) {
                g_jpeg_copy = static_cast<uint8_t *>(grown);
                g_jpeg_copy_cap = fb->len;
            }
            ok = grown != nullptr;
        }
        if (ok) {
            memcpy(g_jpeg_copy, fb->buf, fb->len);
            g_jpeg = g_jpeg_copy;
            g_jpeg_len = fb->len;
        }
    }
    release_frame(fb);
    return ok;
}

// Frees everything init_camera() set up, stores the error and returns false.
bool abort_camera_init(const char *err) {
    if (g_cap_start_sem) vSemaphoreDelete(g_cap_start_sem);
    if (g_cap_done_sem) vSemaphoreDelete(g_cap_done_sem);
    g_cap_start_sem = g_cap_done_sem = nullptr;
    heap_caps_free(g_jpeg_copy);
    g_jpeg_copy = nullptr;
    free_jpeg_decoder();
    esp_camera_deinit();
    g_cam_err = err;
    return false;
}

}  // namespace

bool init_camera() {
    camera_config_t cfg = {};
    cfg.pin_pwdn = CAM_PIN_PWDN;
    cfg.pin_reset = CAM_PIN_RESET;
    cfg.pin_xclk = CAM_PIN_XCLK;
    cfg.pin_sccb_sda = CAM_PIN_SIOD;
    cfg.pin_sccb_scl = CAM_PIN_SIOC;
    cfg.pin_d7 = CAM_PIN_Y9;
    cfg.pin_d6 = CAM_PIN_Y8;
    cfg.pin_d5 = CAM_PIN_Y7;
    cfg.pin_d4 = CAM_PIN_Y6;
    cfg.pin_d3 = CAM_PIN_Y5;
    cfg.pin_d2 = CAM_PIN_Y4;
    cfg.pin_d1 = CAM_PIN_Y3;
    cfg.pin_d0 = CAM_PIN_Y2;
    cfg.pin_vsync = CAM_PIN_VSYNC;
    cfg.pin_href = CAM_PIN_HREF;
    cfg.pin_pclk = CAM_PIN_PCLK;
    cfg.xclk_freq_hz = CAM_XCLK_HZ;
    cfg.ledc_timer = LEDC_TIMER_0;
    cfg.ledc_channel = LEDC_CHANNEL_0;
    cfg.pixel_format = PIXFORMAT_JPEG;
    cfg.frame_size = FRAMESIZE_SXGA;
    cfg.jpeg_quality = CAM_DEFAULT_JPEG_Q;
    cfg.fb_count = CONTINUOUS_CAPTURE ? 2 : 1;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode = CONTINUOUS_CAPTURE ? CAMERA_GRAB_LATEST : CAMERA_GRAB_WHEN_EMPTY;

    const esp_err_t err = esp_camera_init(&cfg);
    if (err != ESP_OK) {
        char buf[64];
        snprintf(buf, sizeof(buf), "esp_camera_init_failed_0x%x", static_cast<unsigned>(err));
        g_cam_err = buf;
        return false;
    }

    const bool decoder_ok = init_jpeg_decoder(CAM_SXGA_W, CAM_SXGA_H);
    if (CONTINUOUS_CAPTURE) {
        g_jpeg_copy = static_cast<uint8_t *>(heap_caps_malloc(g_jpeg_copy_cap, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    }
    if (!decoder_ok || (CONTINUOUS_CAPTURE && !g_jpeg_copy)) {
        return abort_camera_init("Failed to allocate PSRAM SXGA RGB565/JPEG buffers");
    }

    // Drop initial frames so OV2640 auto-exposure/AWB settle.
    for (int i = 0; i < 2; ++i) {
        if (camera_fb_t *warm = grab_frame()) release_frame(warm);
    }

    if (CONTINUOUS_CAPTURE) {
        g_cap_start_sem = xSemaphoreCreateBinary();
        g_cap_done_sem = xSemaphoreCreateBinary();
        if (!g_cap_start_sem || !g_cap_done_sem ||
            xTaskCreatePinnedToCore(capture_task_fn, "cam_overlap", 3072, nullptr, 1, nullptr, 0) != pdPASS) {
            return abort_camera_init("Failed to start the background capture task");
        }
    }
    g_cam_ok = true;
    return true;
}

// Starts grabbing the next frame in the background (no-op if one is pending or capture is on demand).
void trigger_async_capture() {
    if (!CONTINUOUS_CAPTURE || !g_cam_ok || g_cap_inflight || g_next_fb) return;
    g_cap_inflight = true;
    xSemaphoreGive(g_cap_start_sem);
}

// Takes one JPEG frame, available through jpeg_data() until the next call. Uses the background frame if allowed.
bool acquire_jpeg_frame(bool use_overlap, uint8_t quality, CaptureTiming &timing) {
    timing = {};
    g_jpeg = nullptr;  // On demand, the held buffer goes back to the driver below.
    g_jpeg_len = 0;
    if (!g_cam_ok || !wait_inflight_capture(timing.wait_ms)) return false;

    const bool change_quality = quality >= 4 && quality <= 63 && quality != g_cam_jpeg_q;
    camera_fb_t *fb = std::exchange(g_next_fb, nullptr);
    if (fb && (!use_overlap || change_quality)) {
        esp_camera_fb_return(fb);
        fb = nullptr;
    }
    if (change_quality) {
        if (sensor_t *s = esp_camera_sensor_get()) s->set_quality(s, quality);
        g_cam_jpeg_q = quality;
    }

    if (fb) {
        timing.background_ms = g_next_cap_ms;
        timing.overlapped = true;
    } else {
        int64_t t = esp_timer_get_time();
        fb = grab_frame();
        timing.wait_ms += lap_ms(t);
        timing.background_ms = timing.wait_ms;
    }
    return fb && keep_jpeg(fb);
}

bool camera_ok() { return g_cam_ok; }
const char *camera_error() { return g_cam_err.c_str(); }
int camera_jpeg_quality() { return g_cam_jpeg_q; }
const uint8_t *jpeg_data() { return g_jpeg; }
size_t jpeg_size() { return g_jpeg_len; }

}  // namespace headcount
