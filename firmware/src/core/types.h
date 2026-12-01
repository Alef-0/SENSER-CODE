#pragma once

namespace headcount {

struct BoxDet {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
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
