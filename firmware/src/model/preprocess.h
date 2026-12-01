#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "core/types.h"
#include "dl_model_base.hpp"

namespace headcount {

namespace {

constexpr int LETTERBOX_GRAY = 114;
constexpr float AVERAGE_BELOW_SCALE = 0.85f;  // Average pixels when shrinking more than this; else interpolate.

dl::TensorBase *g_input = nullptr;  // INT8, 1 x g_imgsz x g_imgsz x 3; set by init_input().
int g_imgsz = 0;
int8_t g_input_lut[256];  // Quantized input value for each 8-bit color value.
int8_t g_lut5[32];        // The same for 5-bit (red, blue) and 6-bit (green) RGB565 values.
int8_t g_lut6[64];

// The two source rows (or columns) read for one output row (or column).
struct AxisSample {
    int first;
    int second;
    int second_weight;  // 0-256; only used when interpolating.
};

std::vector<AxisSample> sample_axis(int out_size, float src_per_out, int src_start, int src_last, bool average) {
    std::vector<AxisSample> samples(out_size);
    for (int i = 0; i < out_size; ++i) {
        AxisSample &s = samples[i];
        if (average) {
            s.first = src_start + static_cast<int>((i + 0.25f) * src_per_out);
            s.second = src_start + static_cast<int>((i + 0.75f) * src_per_out);
        } else {
            const float pos = (i + 0.5f) * src_per_out - 0.5f;
            const int base = static_cast<int>(floorf(pos));
            s.first = src_start + base;
            s.second = s.first + 1;
            s.second_weight = std::clamp(static_cast<int>(lroundf((pos - base) * 256.0f)), 0, 256);
        }
        s.first = std::clamp(s.first, src_start, src_last);
        s.second = std::clamp(s.second, src_start, src_last);
    }
    return samples;
}

// Writes `pixels` gray padding pixels and returns the position after them.
inline int8_t *fill_gray(int8_t *dst, int pixels) {
    const size_t bytes = static_cast<size_t>(pixels) * 3;
    memset(dst, g_input_lut[LETTERBOX_GRAY], bytes);
    return dst + bytes;
}

}  // namespace

// Checks the model input and builds its lookup table. Returns an error, or nullptr if the input is supported.
const char *init_input(dl::TensorBase *input) {
    const auto &shape = input->shape;
    if (shape.size() != 4 || shape[1] != shape[2] || shape[3] != 3 || input->dtype != dl::DATA_TYPE_INT8) {
        return "Expected a square 1xNxNx3 INT8 input";
    }
    g_input = input;
    g_imgsz = shape[1];
    const float inv_scale = DL_RESCALE(input->exponent.get());
    for (int v = 0; v < 256; ++v) {
        const int q = static_cast<int>(lroundf(v / 255.0f * inv_scale));
        g_input_lut[v] = static_cast<int8_t>(std::clamp(q, DL_QUANT8_MIN, DL_QUANT8_MAX));
    }
    for (int v = 0; v < 32; ++v) g_lut5[v] = g_input_lut[(v << 3) | (v >> 2)];
    for (int v = 0; v < 64; ++v) g_lut6[v] = g_input_lut[(v << 2) | (v >> 4)];
    return nullptr;
}

int model_imgsz() { return g_imgsz; }
const dl::TensorBase *model_input() { return g_input; }

// The input tensor as bytes. An RGB888 tile has the same size, so it can be received straight into it.
uint8_t *input_bytes() { return static_cast<uint8_t *>(g_input->data); }
size_t input_size() { return static_cast<size_t>(g_imgsz) * g_imgsz * 3; }

// Quantizes RGB888 pixels already stored in the input tensor.
void quantize_input() {
    uint8_t *data = input_bytes();
    const size_t size = input_size();
    for (size_t i = 0; i < size; ++i) data[i] = static_cast<uint8_t>(g_input_lut[data[i]]);
}

// Resizes one window of an RGB565 frame to fit the model input and pads the rest with gray.
LetterboxMeta letterbox_rgb565_to_input(const uint16_t *frame, int frame_w, int frame_h, const TileWindow &win) {
    const float scale = std::min(static_cast<float>(g_imgsz) / win.width(),
                                 static_cast<float>(g_imgsz) / win.height());
    const int new_w = std::clamp(static_cast<int>(lroundf(win.width() * scale)), 1, g_imgsz);
    const int new_h = std::clamp(static_cast<int>(lroundf(win.height() * scale)), 1, g_imgsz);
    const int pad_x = (g_imgsz - new_w) / 2;
    const int pad_y = (g_imgsz - new_h) / 2;

    // Averaging 2x2 points preserves small distant heads; interpolation suits near-1:1 or enlarged crops.
    const bool average = scale < AVERAGE_BELOW_SCALE;
    const float src_per_out = 1.0f / scale;
    const auto cols = sample_axis(new_w, src_per_out, win.x1, std::min(frame_w, win.x2) - 1, average);
    const auto rows = sample_axis(new_h, src_per_out, win.y1, std::min(frame_h, win.y2) - 1, average);

    int8_t *dst = static_cast<int8_t *>(g_input->data);
    dst = fill_gray(dst, pad_y * g_imgsz);
    for (const AxisSample &row : rows) {
        const uint16_t *top = frame + row.first * frame_w;
        const uint16_t *bottom = frame + row.second * frame_w;
        const int wy = row.second_weight;
        dst = fill_gray(dst, pad_x);
        for (const AxisSample &col : cols) {
            const int wx = col.second_weight;
            const uint16_t p00 = top[col.first], p01 = top[col.second];
            const uint16_t p10 = bottom[col.first], p11 = bottom[col.second];
            // Combines one color channel of the four source pixels, with rounding.
            const auto blend = [&](int shift, int mask) {
                const int c00 = (p00 >> shift) & mask, c01 = (p01 >> shift) & mask;
                const int c10 = (p10 >> shift) & mask, c11 = (p11 >> shift) & mask;
                if (average) return (c00 + c01 + c10 + c11 + 2) >> 2;
                return ((256 - wx) * (256 - wy) * c00 + wx * (256 - wy) * c01 +
                        (256 - wx) * wy * c10 + wx * wy * c11 + 32768) >> 16;
            };
            dst[0] = g_lut5[blend(11, 31)];
            dst[1] = g_lut6[blend(5, 63)];
            dst[2] = g_lut5[blend(0, 31)];
            dst += 3;
        }
        dst = fill_gray(dst, g_imgsz - pad_x - new_w);
    }
    fill_gray(dst, (g_imgsz - pad_y - new_h) * g_imgsz);
    return {scale, pad_x, pad_y};
}

}  // namespace headcount
