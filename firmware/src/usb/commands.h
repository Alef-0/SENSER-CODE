#pragma once

#include <Arduino.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "camera/camera.h"
#include "core/app_config.h"
#include "core/recovery.h"
#include "core/status_led.h"
#include "core/timing.h"
#include "core/types.h"
#include "esp_heap_caps.h"
#include "esp_rom_crc.h"
#include "esp_timer.h"
#include "model/model.h"
#include "model/postprocess.h"
#include "model/preprocess.h"
#include "pipeline/pipeline.h"
#include "usb/usb_io.h"

namespace headcount {

namespace {

constexpr uint32_t SERIAL_TIMEOUT_MS = 15000;
constexpr uint32_t IMAGE_READY_TIMEOUT_MS = 3000;
constexpr uint32_t MAX_UPLOAD_JPEG = 2 * 1024 * 1024;  // Leaves about 1 MB of PSRAM free.

// Request formats sent by bench_board.py ('R'), usb_viewer.py ('C') and webcam_viewer.py ('R' and 'F').
struct __attribute__((packed)) RunHeader {
    uint16_t w;
    uint16_t h;
    float conf;
    float iou;
    uint16_t max_det;
    uint8_t mode;
};
static_assert(sizeof(RunHeader) == 15);

struct __attribute__((packed)) CameraHeader {
    float conf;  // Thresholds of 0 or less use the built-in defaults.
    float iou;
    float trigger_conf;
    uint8_t max_tiles;
    uint8_t mode;
    uint8_t use_overlap;
    uint8_t jpeg_quality;
    uint8_t send_image;
};
static_assert(sizeof(CameraHeader) == 17);

struct __attribute__((packed)) JpegHeader {
    float conf;
    float iou;
    float trigger_conf;
    uint8_t max_tiles;
    uint8_t mode;
    uint32_t jpeg_len;
};
static_assert(sizeof(JpegHeader) == 18);

const char *json_bool(bool value) { return value ? "true" : "false"; }
unsigned free_memory(uint32_t caps) { return static_cast<unsigned>(heap_caps_get_free_size(caps)); }
float value_or_default(float value, float fallback) { return value > 0.0f ? value : fallback; }

dl::runtime_mode_t to_runtime_mode(uint8_t mode) {
    if (mode == 0) return dl::RUNTIME_MODE_AUTO;
    return mode == 1 ? dl::RUNTIME_MODE_SINGLE_CORE : dl::RUNTIME_MODE_MULTI_CORE;
}

__attribute__((format(printf, 1, 2))) void send_error(const char *format, ...) {
    char message[160];
    va_list args;
    va_start(args, format);
    vsnprintf(message, sizeof(message), format, args);
    va_end(args);
    Serial.printf("{\"ok\":false,\"err\":\"%s\"}\n", message);
}

void send_tiles(const std::vector<TileWindow> &tiles) {
    Serial.print("\"tiles\":[");
    const char *separator = "";
    for (const auto &t : tiles) {
        Serial.printf("%s[%d,%d,%d,%d,%d]", separator, t.x1, t.y1, t.x2, t.y2, t.is_overview ? 1 : 0);
        separator = ",";
    }
    Serial.print("],");
}

// Prints the boxes and closes the JSON reply.
void send_boxes_and_end(const std::vector<BoxDet> &boxes) {
    Serial.print("\"boxes\":[");
    const char *separator = "";
    for (const auto &b : boxes) {
        Serial.printf("%s[%.1f,%.1f,%.1f,%.1f,%.4f]", separator, b.x1, b.y1, b.x2, b.y2, b.score);
        separator = ",";
    }
    Serial.print("]}\n");
}

void send_info() {
    if (const char *err = model_error()) {
        Serial.printf("{\"ok\":false,\"err\":\"%s\",\"cam_ok\":%s,\"cam_err\":\"%s\"}\n",
                      err, json_bool(camera_ok()), camera_error());
        return;
    }
    const ModelInfo &info = model_info();
    Serial.printf("{\"ok\":true,\"max_upload_jpeg\":%u,\"max_frame_pixels\":%d,\"proportional_zoom\":true,\"imgsz\":%d,\"in_nhwc\":true,\"in_dtype\":\"%s\",\"in_exp\":%d,"
                  "\"param_copy\":%s,\"model_psram\":%u,\"model_sram\":%u,"
                  "\"free_psram\":%u,\"free_sram\":%u,\"cam_ok\":%s,\"cam_res\":\"%dx%d\","
                  "\"cam_continuous\":%s,\"cam_fmt\":\"JPEG\",\"cam_xclk_mhz\":%d,\"cam_jpeg_q\":%d,\"cam_err\":\"%s\","
                  "\"crashes\":%u,\"crash_stage\":\"%s\",\"crash_reason\":%u,"
                  "\"default_conf\":%.4f,\"default_trigger_conf\":%.4f,\"default_iou\":%.4f,\"has_keypoints\":%s,\"heads\":[",
                  static_cast<unsigned>(MAX_UPLOAD_JPEG), CAM_SXGA_W * CAM_SXGA_H, model_imgsz(),
                  dl::dtype_to_string(model_input()->dtype), model_input()->exponent.get(),
                  json_bool(info.param_copy), static_cast<unsigned>(info.psram), static_cast<unsigned>(info.sram),
                  free_memory(MALLOC_CAP_SPIRAM), free_memory(MALLOC_CAP_INTERNAL), json_bool(camera_ok()),
                  CAM_SXGA_W, CAM_SXGA_H, json_bool(CONTINUOUS_CAPTURE), CAM_XCLK_HZ / 1000000, camera_jpeg_quality(), camera_error(),
                  static_cast<unsigned>(crash_record().count), stage_name(crash_record().crash_stage),
                  static_cast<unsigned>(crash_record().crash_reason), DEFAULT_DET_CONF, DEFAULT_TRIGGER_CONF, DEFAULT_NMS_IOU,
                  json_bool(model_has_keypoints()));
    const char *separator = "";
    for (const auto &head : model_heads()) {
        Serial.printf("%s{\"stride\":%d,\"h\":%d,\"w\":%d,\"box_dtype\":\"%s\",\"cls_dtype\":\"%s\"}",
                      separator, head.stride, head.h, head.w,
                      dl::dtype_to_string(head.box->dtype), dl::dtype_to_string(head.cls->dtype));
        separator = ",";
    }
    Serial.print("]}\n");
}

// Receives `size` bytes into `dst`, acknowledging each chunk, and checks their CRC. Sends the error reply on
// failure.
bool receive_payload(uint8_t *dst, size_t size) {
    constexpr size_t CHUNK = 8192;
    set_status(Status::RECEIVING);
    const DirectRx direct_rx;  // Start before 'G', which tells the PC to send.
    Serial.write('G');
    Serial.flush();
    for (size_t offset = 0; offset < size; offset += CHUNK) {
        if (!read_exact(dst + offset, std::min(CHUNK, size - offset), SERIAL_TIMEOUT_MS)) {
            send_error("payload_timeout_at_%u", static_cast<unsigned>(offset));
            return false;
        }
        Serial.write('A');
        Serial.flush();
    }
    uint32_t sent_crc = 0;
    if (!read_exact(&sent_crc, sizeof(sent_crc), SERIAL_TIMEOUT_MS)) {
        send_error("crc_timeout");
        return false;
    }
    const uint32_t crc = esp_rom_crc32_le(0, dst, size);
    if (crc != sent_crc) {
        send_error("crc_mismatch_%08lx_%08lx", static_cast<unsigned long>(crc), static_cast<unsigned long>(sent_crc));
        return false;
    }
    return true;
}

// 'R': runs the model on one tile sent by the PC.
void handle_run() {
    RunHeader hdr;
    if (!read_exact(&hdr, sizeof(hdr), SERIAL_TIMEOUT_MS)) return send_error("header_timeout");
    if (model_error()) return send_error("not_ready:%s", model_error());
    if (hdr.w != model_imgsz() || hdr.h != model_imgsz()) {
        return send_error("bad_dims_%ux%u_expected_%d", hdr.w, hdr.h, model_imgsz());
    }
    if (!std::isfinite(hdr.conf) || !std::isfinite(hdr.iou)) return send_error("bad_thresholds");
    if (!receive_payload(input_bytes(), input_size())) return;

    set_status(Status::INFERRING);
    int64_t t = esp_timer_get_time();
    quantize_input();
    const float pre_ms = lap_ms(t);
    run_model(to_runtime_mode(hdr.mode));
    const float inf_ms = lap_ms(t);
    const auto boxes = decode_heads(hdr.conf, hdr.iou, hdr.max_det);
    const float dec_ms = lap_ms(t);

    set_status(Status::SENDING);
    Serial.printf("{\"ok\":true,\"pre_ms\":%.2f,\"inf_ms\":%.2f,\"dec_ms\":%.2f,", pre_ms, inf_ms, dec_ms);
    send_boxes_and_end(boxes);
}

// 'C': captures and processes one camera frame, then sends the JPEG if requested.
void handle_camera() {
    CameraHeader hdr;
    if (!read_exact(&hdr, sizeof(hdr), SERIAL_TIMEOUT_MS)) return send_error("cam_header_timeout");
    if (model_error()) return send_error("model_not_ready:%s", model_error());
    if (!camera_ok()) return send_error("camera_not_ready:%s", camera_error());

    const FrameRequest req = {
        .conf = value_or_default(hdr.conf, DEFAULT_DET_CONF),
        .iou = value_or_default(hdr.iou, DEFAULT_NMS_IOU),
        .trigger_conf = value_or_default(hdr.trigger_conf, DEFAULT_TRIGGER_CONF),
        .max_tiles = std::min<int>(hdr.max_tiles, MAX_ZOOM_TILES),
        .mode = to_runtime_mode(hdr.mode),
        .use_overlap = hdr.use_overlap != 0,
        .jpeg_quality = hdr.jpeg_quality,
        .proportional_zoom = false,
    };
    FrameResult res;
    if (const char *err = run_frame(req, res)) return send_error("%s", err);

    set_status(Status::SENDING);
    const size_t jpeg_len = hdr.send_image ? jpeg_size() : 0;
    const uint32_t jpeg_crc = hdr.send_image ? esp_rom_crc32_le(0, jpeg_data(), jpeg_len) : 0;
    Serial.printf("{\"ok\":true,\"width\":%d,\"height\":%d,\"jpeg_len\":%u,\"jpeg_crc\":%u,"
                  "\"overlapped\":%s,\"passes\":%u,\"cap_wait_ms\":%.2f,\"cap_bg_ms\":%.2f,"
                  "\"jpeg_dec_ms\":%.2f,\"pre_ms\":%.2f,\"inf_ms\":%.2f,\"dec_ms\":%.2f,"
                  "\"total_ms\":%.2f,\"free_psram\":%u,\"free_sram\":%u,",
                  res.width, res.height, static_cast<unsigned>(jpeg_len), static_cast<unsigned>(jpeg_crc),
                  json_bool(res.capture.overlapped), static_cast<unsigned>(res.tiles.size()),
                  res.capture.wait_ms, res.capture.background_ms,
                  res.jpeg_dec_ms, res.pre_ms, res.inf_ms, res.dec_ms, res.total_ms,
                  free_memory(MALLOC_CAP_SPIRAM), free_memory(MALLOC_CAP_INTERNAL));
    send_tiles(res.tiles);
    send_boxes_and_end(res.boxes);
    Serial.flush();

    // The PC sends 'J' once it is ready to receive the image.
    if (jpeg_len > 0 && wait_for_byte('J', IMAGE_READY_TIMEOUT_MS)) {
        write_all(jpeg_data(), jpeg_len, SERIAL_TIMEOUT_MS);
    }
}

// 'F': runs the full-frame pipeline on one JPEG sent by the PC.
void handle_jpeg() {
    JpegHeader hdr;
    if (!read_exact(&hdr, sizeof(hdr), SERIAL_TIMEOUT_MS)) return send_error("jpeg_header_timeout");
    if (model_error()) return send_error("model_not_ready:%s", model_error());
    if (!camera_ok()) return send_error("jpeg_buffers_not_ready:%s", camera_error());
    if (!std::isfinite(hdr.conf) || !std::isfinite(hdr.iou) || !std::isfinite(hdr.trigger_conf)) {
        return send_error("bad_thresholds");
    }
    if (hdr.jpeg_len == 0 || hdr.jpeg_len > MAX_UPLOAD_JPEG) {
        return send_error("bad_jpeg_size_%u", static_cast<unsigned>(hdr.jpeg_len));
    }
    const std::unique_ptr<uint8_t, decltype(&heap_caps_free)> jpeg(
        static_cast<uint8_t *>(heap_caps_malloc(hdr.jpeg_len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)), heap_caps_free);
    if (!jpeg) return send_error("jpeg_alloc_failed");
    if (!receive_payload(jpeg.get(), hdr.jpeg_len)) return;

    const FrameRequest req = {
        .conf = hdr.conf,
        .iou = hdr.iou,
        .trigger_conf = hdr.trigger_conf,
        .max_tiles = hdr.max_tiles == UNLIMITED_TILES ? UNLIMITED_TILES
                                                      : std::min<int>(hdr.max_tiles, MAX_PROPORTIONAL_TILES),
        .mode = to_runtime_mode(hdr.mode),
        .use_overlap = false,
        .jpeg_quality = 0,
        .proportional_zoom = true,
    };
    FrameResult res;
    if (const char *err = run_jpeg(jpeg.get(), hdr.jpeg_len, req, res)) return send_error("%s", err);

    set_status(Status::SENDING);
    Serial.printf("{\"ok\":true,\"jpeg_width\":%d,\"jpeg_height\":%d,\"width\":%d,\"height\":%d,"
                  "\"jpeg_dec_ms\":%.2f,\"pre_ms\":%.2f,\"inf_ms\":%.2f,\"dec_ms\":%.2f,\"total_ms\":%.2f,",
                  res.jpeg_width, res.jpeg_height, res.width, res.height, res.jpeg_dec_ms, res.pre_ms, res.inf_ms, res.dec_ms, res.total_ms);
    send_tiles(res.tiles);
    send_boxes_and_end(res.boxes);
}

}  // namespace

// Handles one command byte read from USB ('I', 'R', 'C' or 'F'); ignores others.
void handle_command(int cmd) {
    switch (cmd) {
        case 'I': return send_info();
        case 'R': return handle_run();
        case 'C': return handle_camera();
        case 'F': return handle_jpeg();
    }
}

}  // namespace headcount
