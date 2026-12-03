// Publisher firmware: publishes BME280 sensor JSON (/Sensor) every 5s and
// OV2640 SXGA JPEG (/Image) + ESP-DL head-detection JSON (/Camera) every 30s.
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

uint32_t g_sensor_seq = 0;
uint32_t g_camera_seq = 0;
uint32_t g_last_sensor_ms = 0;
uint32_t g_last_camera_ms = 0;
bool g_first_sensor = true;
bool g_first_camera = true;

void run_sensor_cycle() {
    int64_t cycle_t = esp_timer_get_time();
    const headcount::Bme280Reading sensor = headcount::read_bme280();
    const float bme_ms = headcount::lap_ms(cycle_t);

    ++g_sensor_seq;
    headcount::set_status(headcount::Status::SENDING);
    const headcount::SensorPublishResult pub = headcount::publish_sensor_json(sensor, g_sensor_seq, bme_ms);
    const float total_ms = headcount::lap_ms(cycle_t);
    headcount::end_request();

    if (sensor.ok) {
        Serial.printf(
            "[SENSOR #%lu] T=%.2fC H=%.1f%% P=%.1fhPa (rst=%lu) | bme=%.0f up=%.0f(%d) total=%.0fms | conn=%lu "
            "SRAM=%u\n",
            static_cast<unsigned long>(g_sensor_seq), sensor.temperature_c, sensor.humidity_pct, sensor.pressure_hpa,
            static_cast<unsigned long>(sensor.chip_resets), bme_ms, pub.upload_ms, pub.http_code, total_ms,
            static_cast<unsigned long>(headcount::publish_connections()),
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    } else {
        Serial.printf("[SENSOR #%lu] BME280=FAIL | bme=%.0f up=%.0f(%d) total=%.0fms | conn=%lu SRAM=%u\n",
                      static_cast<unsigned long>(g_sensor_seq), bme_ms, pub.upload_ms, pub.http_code, total_ms,
                      static_cast<unsigned long>(headcount::publish_connections()),
                      static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    }
}

void run_camera_cycle() {
    if (!headcount::camera_ok() || headcount::model_error()) {
        Serial.printf("[ERR] Camera/model not ready: cam_ok=%d model_err='%s'\n", headcount::camera_ok() ? 1 : 0,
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
        // Always a new picture, taken at the start of this cycle. Overlap would take it during the last
        // inference and keep it until the next cycle, so the image sent would be CAMERA_INTERVAL_MS old.
        .use_overlap = false,
        .jpeg_quality = 0,
        .proportional_zoom = false,
    };

    headcount::FrameResult res;
    if (const char *err = headcount::run_frame(req, res)) {
        Serial.printf("[ERR] Pipeline failed: %s\n", err);
        headcount::end_request();
        return;
    }

    ++g_camera_seq;
    headcount::set_status(headcount::Status::SENDING);
    const headcount::CameraPublishResult pub =
        headcount::publish_camera_and_json(res, g_camera_seq, headcount::jpeg_data(), headcount::jpeg_size());
    const float cycle_ms = headcount::lap_ms(cycle_t);
    headcount::end_request();

    size_t face_count = 0;
    if (headcount::model_has_keypoints()) {
        for (const auto &b : res.boxes) {
            if (b.has_face) ++face_count;
        }
    }
    Serial.printf(
        "[CAMERA #%lu] %dx%d %uB | heads=%u faces=%u passes=%u | cap=%.0f dec=%.0f pre=%.0f inf=%.0f post=%.0f "
        "upImg=%.0f(%d) upCam=%.0f(%d) total=%.0fms | conn=%lu SRAM=%u PSRAM=%u\n",
        static_cast<unsigned long>(g_camera_seq), res.width, res.height,
        static_cast<unsigned>(headcount::jpeg_size()), static_cast<unsigned>(res.boxes.size()),
        static_cast<unsigned>(face_count), static_cast<unsigned>(res.tiles.size()), res.capture.wait_ms,
        res.jpeg_dec_ms, res.pre_ms, res.inf_ms, res.dec_ms, pub.image_ms, pub.image_http, pub.json_ms,
        pub.json_http, cycle_ms, static_cast<unsigned long>(headcount::publish_connections()),
        static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
        static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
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
    const auto &minfo = headcount::model_info();
    Serial.printf("[INIT] Model ESP-DL: %s (%s | kpts=%s param_copy=%s model_psram=%u model_sram=%u free_psram=%u free_sram=%u)\n",
                  model_ok ? "OK" : "FAILED", headcount::model_error() ? headcount::model_error() : "ready",
                  headcount::model_has_keypoints() ? "yes" : "no", minfo.param_copy ? "yes" : "no",
                  static_cast<unsigned>(minfo.psram), static_cast<unsigned>(minfo.sram),
                  static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
                  static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));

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

    bool did_work = false;
    const uint32_t now_sensor = millis();
    if (g_first_sensor || (now_sensor - g_last_sensor_ms) >= headcount::sensor_interval_ms()) {
        g_first_sensor = false;
        g_last_sensor_ms = now_sensor;
        run_sensor_cycle();
        did_work = true;
    }

    const uint32_t now_camera = millis();
    if (g_first_camera || (now_camera - g_last_camera_ms) >= headcount::camera_interval_ms()) {
        g_first_camera = false;
        g_last_camera_ms = now_camera;
        run_camera_cycle();
        did_work = true;
    }

    if (!did_work) {
        delay(20);
    }
}
