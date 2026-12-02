// Publisher firmware: captures SXGA JPEG from OV2640, runs ESP-DL head detection,
// reads BME280 environmental sensor, and publishes /Image and /JSON to an ngrok API server.
#include <Arduino.h>

// Avoid global typedef collision: both esp32-camera (C header) and Adafruit_Sensor define sensor_t.
#define sensor_t cam_sensor_t
#include "camera/camera.h"
#undef sensor_t

#include "core/app_config.h"
#include "core/recovery.h"
#include "core/status_led.h"
#include "core/timing.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "model/model.h"
#include "net/publisher.h"
#include "pipeline/pipeline.h"
#include "sdkconfig.h"
#include "sensor/bme280.h"

#if CONFIG_ESP32S3_DATA_CACHE_SIZE != 0x10000 || CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE != 64
#error "Wrong Arduino libraries: this firmware needs the 64 KB cache build. See firmware/instructions.txt."
#endif

namespace {

uint32_t g_frame_seq = 0;
uint32_t g_last_cycle_start_ms = 0;
bool g_first_cycle = true;

void run_publish_cycle() {
    if (!headcount::camera_ok() || headcount::model_error()) {
        Serial.printf("[ERR] Not ready: cam_ok=%d model_err='%s'\n", headcount::camera_ok() ? 1 : 0,
                      headcount::model_error() ? headcount::model_error() : "");
        return;
    }

    int64_t cycle_t = esp_timer_get_time();
    const headcount::FrameRequest req = {
        .conf = DEFAULT_DET_CONF,
        .iou = DEFAULT_NMS_IOU,
        .trigger_conf = DEFAULT_TRIGGER_CONF,
        .max_tiles = headcount::MAX_ZOOM_TILES,
        .mode = dl::RUNTIME_MODE_MULTI_CORE,
        .use_overlap = headcount::CONTINUOUS_CAPTURE,
        .jpeg_quality = 0,
        .proportional_zoom = false,
    };

    headcount::FrameResult res;
    if (const char *err = headcount::run_frame(req, res)) {
        Serial.printf("[ERR] Pipeline failed: %s\n", err);
        headcount::end_request();
        return;
    }

    int64_t bme_t = esp_timer_get_time();
    const headcount::Bme280Reading sensor = headcount::read_bme280();
    const float bme_ms = headcount::lap_ms(bme_t);

    ++g_frame_seq;
    headcount::set_status(headcount::Status::SENDING);
    const headcount::PublishResult pub = headcount::publish_frame_and_json(
        res, sensor, g_frame_seq, headcount::jpeg_data(), headcount::jpeg_size(), bme_ms);
    const float cycle_ms = headcount::lap_ms(cycle_t);
    headcount::end_request();

    if (sensor.ok) {
        Serial.printf(
            "[#%lu] %dx%d %uB | heads=%u passes=%u | T=%.2fC H=%.1f%% P=%.1fhPa (rst=%lu) | "
            "cap=%.0f dec=%.0f inf=%.0f bme=%.0f upImg=%.0f(%d) upJson=%.0f(%d) total=%.0fms | SRAM=%u\n",
            static_cast<unsigned long>(g_frame_seq), res.width, res.height,
            static_cast<unsigned>(headcount::jpeg_size()), static_cast<unsigned>(res.boxes.size()),
            static_cast<unsigned>(res.tiles.size()), sensor.temperature_c, sensor.humidity_pct, sensor.pressure_hpa,
            static_cast<unsigned long>(sensor.chip_resets), res.capture.wait_ms, res.jpeg_dec_ms, res.inf_ms, bme_ms,
            pub.image_ms, pub.image_http, pub.json_ms, pub.json_http, cycle_ms,
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    } else {
        Serial.printf(
            "[#%lu] %dx%d %uB | heads=%u passes=%u | BME280=FAIL | "
            "cap=%.0f dec=%.0f inf=%.0f bme=%.0f upImg=%.0f(%d) upJson=%.0f(%d) total=%.0fms | SRAM=%u\n",
            static_cast<unsigned long>(g_frame_seq), res.width, res.height,
            static_cast<unsigned>(headcount::jpeg_size()), static_cast<unsigned>(res.boxes.size()),
            static_cast<unsigned>(res.tiles.size()), res.capture.wait_ms, res.jpeg_dec_ms, res.inf_ms, bme_ms,
            pub.image_ms, pub.image_http, pub.json_ms, pub.json_http, cycle_ms,
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    }
}

}  // namespace

void setup() {
    headcount::init_crash_record();
    headcount::configure_watchdog();

    Serial.begin(SERIAL_BAUD);
    const uint32_t start_ms = millis();
    while (!Serial && (millis() - start_ms) < 2500) {
        delay(10);
    }

    Serial.println("\n=== ESP32-S3 SXGA + BME280 Publisher ===");
    // Keep camera -> model order: it determines SRAM/PSRAM layout.
    const bool cam_ok = headcount::init_camera();
    Serial.printf("[INIT] Camera SXGA: %s (%s)\n", cam_ok ? "OK" : "FAILED", headcount::camera_error());

    const bool model_ok = headcount::load_partition_model();
    Serial.printf("[INIT] Model ESP-DL: %s (%s)\n", model_ok ? "OK" : "FAILED",
                  headcount::model_error() ? headcount::model_error() : "ready");

    const bool bme_ok = headcount::init_bme280();
    Serial.printf("[INIT] BME280: %s (addr=0x%02X)\n", bme_ok ? "OK" : "NOT FOUND",
                  static_cast<unsigned>(headcount::bme280_addr()));

    headcount::watch_this_task();
    headcount::init_publisher();
    headcount::set_status(headcount::Status::IDLE);
}

void loop() {
    headcount::feed_watchdog();
    headcount::poll_serial_config();
    headcount::update_status_led();

    const uint32_t now = millis();
    if (g_first_cycle || (now - g_last_cycle_start_ms) >= headcount::publish_interval_ms()) {
        g_first_cycle = false;
        g_last_cycle_start_ms = now;
        run_publish_cycle();
    } else {
        delay(20);
    }
}
