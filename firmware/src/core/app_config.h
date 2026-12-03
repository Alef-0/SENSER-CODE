#pragma once

#include <cstdint>

// Thresholds for the deployed model (new_model/weights/thresholds.json). usb_viewer.py overrides them with build flags.
#ifndef DEFAULT_DET_CONF
#define DEFAULT_DET_CONF 0.375f
#endif
#ifndef DEFAULT_TRIGGER_CONF
#define DEFAULT_TRIGGER_CONF 0.10f
#endif
#ifndef DEFAULT_NMS_IOU
#define DEFAULT_NMS_IOU 0.45f
#endif

// 0: the camera takes one picture per 'C' request and captures nothing in between.
// 1: it captures all the time, which overlapped capture needs.
#ifndef CAMERA_CONTINUOUS
#define CAMERA_CONTINUOUS 0
#endif

namespace headcount {

constexpr bool CONTINUOUS_CAPTURE = CAMERA_CONTINUOUS != 0;
constexpr uint8_t LED_BRIGHTNESS = 16;  // Out of 255. Yellow splits it between red and green.
constexpr uint32_t LED_HOLD_MS = 300;
// Must be longer than any wait for the PC (15 s) and shorter than webcam_viewer.py's timeout (45 s).
constexpr uint32_t WATCHDOG_TIMEOUT_MS = 20000;
constexpr int MAX_ZOOM_TILES = 4;
// For 'F' only; these match webcam_viewer.py.
constexpr int MIN_PROPORTIONAL_TILES = 4;
constexpr int MAX_PROPORTIONAL_TILES = 10;
constexpr int UNLIMITED_TILES = 255;
constexpr int MAX_DETECTIONS = 300;
constexpr float TILE_OVERLAP = 0.20f;
constexpr float MERGE_IOS_THR = 0.65f;
constexpr float FACE_KPT_VIS_THR = 0.50f;  // Per-keypoint sigmoid visibility cutoff.
constexpr int FACE_KPT_MIN_VISIBLE = 3;    // Minimum visible keypoints out of 5 to mark a face.

}  // namespace headcount
