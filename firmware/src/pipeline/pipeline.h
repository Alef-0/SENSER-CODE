#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "camera/camera.h"
#include "camera/jpeg_decoder.h"
#include "core/app_config.h"
#include "core/recovery.h"
#include "core/status_led.h"
#include "core/timing.h"
#include "core/types.h"
#include "dl_model_base.hpp"
#include "esp_timer.h"
#include "model/model.h"
#include "model/postprocess.h"
#include "model/preprocess.h"
#include "pipeline/tiling.h"

namespace headcount {

struct FrameRequest {
    float conf;
    float iou;
    float trigger_conf;
    int max_tiles;
    dl::runtime_mode_t mode;
    bool use_overlap;
    uint8_t jpeg_quality;
    bool proportional_zoom;  // True for 'F'; false uses the original planner.
};

struct FrameResult {
    int width = 0;  // Decoded size; tiles and boxes use these pixels.
    int height = 0;
    int jpeg_width = 0;  // Size of the JPEG itself; larger if it was shrunk to fit the frame buffer.
    int jpeg_height = 0;
    CaptureTiming capture;
    float jpeg_dec_ms = 0.0f;
    float pre_ms = 0.0f;
    float inf_ms = 0.0f;
    float dec_ms = 0.0f;
    float total_ms = 0.0f;
    std::vector<TileWindow> tiles;
    std::vector<BoxDet> boxes;
};

namespace {

// Runs the model on one window and returns its boxes in frame pixels. Adds the window and timings to `out`.
std::vector<BoxDet> detect_window(const FrameRequest &req, const TileWindow &win, float conf, bool start_capture,
                                  FrameResult &out) {
    feed_watchdog();  // Unlimited zooms can take longer in total than the watchdog allows.
    out.tiles.push_back(win);
    int64_t t = esp_timer_get_time();
    const LetterboxMeta meta = letterbox_rgb565_to_input(rgb565_frame(), out.width, out.height, win);
    out.pre_ms += lap_ms(t);

    if (start_capture) trigger_async_capture();
    run_model(req.mode);
    out.inf_ms += lap_ms(t);

    auto boxes = decode_heads(conf, req.iou, MAX_DETECTIONS);
    unletterbox_boxes(boxes, meta, win);
    filter_seam_fragments(boxes, win, out.width, out.height);  // Does nothing for the overview: it has no seams.
    out.dec_ms += lap_ms(t);
    return boxes;
}

// Decodes a JPEG, then runs the overview pass and any guided-ROI zoom passes. Returns an error, or nullptr
// on success.
const char *detect_jpeg(const uint8_t *jpg, size_t jpg_len, const FrameRequest &req, FrameResult &out) {
    set_status(Status::INFERRING);
    int64_t t = esp_timer_get_time();
    if (!decode_jpeg_to_rgb565(jpg, jpg_len, out.width, out.height, out.jpeg_width, out.jpeg_height)) {
        return "jpeg_decode_failed";
    }
    out.jpeg_dec_ms = lap_ms(t);

    // With overlap on, the next capture starts during the last inference. Only the zoom plan shows
    // whether the overview was the last one, unless zoom is off.
    const TileWindow overview = {0, 0, out.width, out.height, true};
    auto boxes = detect_window(req, overview, std::min(req.conf, req.trigger_conf),
                               req.use_overlap && req.max_tiles == 0, out);
    const auto zooms =
        req.proportional_zoom
            ? plan_proportional_windows(boxes, out.width, out.height, req.max_tiles, model_imgsz())
            : compute_guided_roi_windows(boxes, out.width, out.height, req.max_tiles);
    if (req.use_overlap && zooms.empty()) trigger_async_capture();

    // The trigger threshold only guides the zoom; reported boxes must pass the detection threshold.
    std::erase_if(boxes, [&](const BoxDet &b) { return b.score < req.conf; });
    for (size_t i = 0; i < zooms.size(); ++i) {
        const bool is_last = i + 1 == zooms.size();
        const auto zoom_boxes = detect_window(req, zooms[i], req.conf, req.use_overlap && is_last, out);
        boxes.insert(boxes.end(), zoom_boxes.begin(), zoom_boxes.end());
    }

    t = esp_timer_get_time();
    out.boxes = merge_boxes_nms_ios(std::move(boxes), req.iou, MERGE_IOS_THR, MAX_DETECTIONS);
    out.dec_ms += lap_ms(t);
    return nullptr;
}

}  // namespace

// Captures one frame and detects heads in it. The model and camera must be ready. Returns an error, or
// nullptr on success.
const char *run_frame(const FrameRequest &req, FrameResult &out) {
    out = {};
    set_status(Status::RECEIVING);
    int64_t t = esp_timer_get_time();
    if (!acquire_jpeg_frame(req.use_overlap, req.jpeg_quality, out.capture)) return "camera_capture_failed";
    const char *err = detect_jpeg(jpeg_data(), jpeg_size(), req, out);
    out.total_ms = lap_ms(t);
    return err;
}

// Detects heads in the given JPEG instead of a camera frame. Overlap must be off.
const char *run_jpeg(const uint8_t *jpg, size_t jpg_len, const FrameRequest &req, FrameResult &out) {
    out = {};
    int64_t t = esp_timer_get_time();
    const char *err = detect_jpeg(jpg, jpg_len, req, out);
    out.total_ms = lap_ms(t);
    return err;
}

}  // namespace headcount
