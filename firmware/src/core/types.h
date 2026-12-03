#pragma once

namespace headcount {

constexpr int FACE_KPTS = 5;  // eye_left, eye_right, nose, mouth_left, mouth_right.

struct Keypoint {
    float x = 0.0f;
    float y = 0.0f;
    float vis = 0.0f;  // Sigmoid visibility confidence in [0, 1].
};

struct BoxDet {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    bool has_face = false;  // True when a pose model predicts enough visible face keypoints.
    Keypoint kpts[FACE_KPTS] = {};
};

struct TileWindow {
    int x1;
    int y1;
    int x2;
    int y2;
    bool is_overview;

    int width() const { return x2 - x1; }
    int height() const { return y2 - y1; }
};

// How a window was resized and padded to fit the model input.
struct LetterboxMeta {
    float scale;
    int pad_x;
    int pad_y;
};

}  // namespace headcount
