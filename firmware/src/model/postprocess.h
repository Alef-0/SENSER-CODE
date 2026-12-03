#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/app_config.h"
#include "core/boxes.h"
#include "core/types.h"
#include "model/model.h"

namespace headcount {

namespace {

// Reads one output value; match_heads() only accepts INT8 and INT16 tensors.
inline float dequantize(const dl::TensorBase *t, int idx, float scale) {
    const int value = (t->dtype == dl::DATA_TYPE_INT8) ? static_cast<const int8_t *>(t->data)[idx]
                                                       : static_cast<const int16_t *>(t->data)[idx];
    return value * scale;
}

// Average distance (in grid cells) of one box side: the softmax-weighted mean of its REG_MAX bins.
float decode_side(const dl::TensorBase *box, int first_bin, float scale) {
    float bins[REG_MAX];
    for (int k = 0; k < REG_MAX; ++k) bins[k] = dequantize(box, first_bin + k, scale);
    const float max_bin = *std::max_element(bins, bins + REG_MAX);
    float sum = 0.0f, weighted = 0.0f;
    for (int k = 0; k < REG_MAX; ++k) {
        const float e = expf(bins[k] - max_bin);
        sum += e;
        weighted += e * k;
    }
    return weighted / sum;
}

}  // namespace

// Decodes the raw outputs and applies NMS; boxes are in model-input pixels.
std::vector<BoxDet> decode_heads(float conf_thr, float iou_thr, int max_det) {
    std::vector<BoxDet> candidates;
    candidates.reserve(256);
    const float conf = std::clamp(conf_thr, 1e-6f, 1.0f - 1e-6f);
    const float logit_thr = logf(conf / (1.0f - conf));  // Skips the sigmoid for low-scoring cells.

    for (const auto &head : model_heads()) {
        const float cls_scale = DL_SCALE(head.cls->exponent.get());
        const float box_scale = DL_SCALE(head.box->exponent.get());
        const float kpt_scale = head.kpt ? DL_SCALE(head.kpt->exponent.get()) : 0.0f;
        const auto to_pixels = [&](float cells) {
            return std::clamp(cells * head.stride, 0.0f, static_cast<float>(model_imgsz()));
        };
        for (int y = 0; y < head.h; ++y) {
            for (int x = 0; x < head.w; ++x) {
                const int cell = y * head.w + x;
                const float logit = dequantize(head.cls, cell, cls_scale);
                if (logit < logit_thr) continue;

                float dist[4];  // Left, top, right, bottom.
                for (int side = 0; side < 4; ++side) {
                    dist[side] = decode_side(head.box, cell * BOX_CHANNELS + side * REG_MAX, box_scale);
                }
                const float cx = x + 0.5f, cy = y + 0.5f;
                BoxDet det = {to_pixels(cx - dist[0]), to_pixels(cy - dist[1]),
                              to_pixels(cx + dist[2]), to_pixels(cy + dist[3]),
                              1.0f / (1.0f + expf(-logit))};
                if (head.kpt) {
                    const int base = cell * KPT_CHANNELS;
                    int visible = 0;
                    for (int k = 0; k < FACE_KPTS; ++k) {
                        const float raw_x = dequantize(head.kpt, base + k * 3 + 0, kpt_scale);
                        const float raw_y = dequantize(head.kpt, base + k * 3 + 1, kpt_scale);
                        const float raw_v = dequantize(head.kpt, base + k * 3 + 2, kpt_scale);
                        const float vis = 1.0f / (1.0f + expf(-raw_v));
                        det.kpts[k] = {to_pixels(raw_x * 2.0f + x), to_pixels(raw_y * 2.0f + y), vis};
                        if (vis >= FACE_KPT_VIS_THR) ++visible;
                    }
                    det.has_face = visible >= FACE_KPT_MIN_VISIBLE;
                }
                candidates.push_back(det);
            }
        }
    }
    return greedy_nms(std::move(candidates), max_det, [iou_thr](const BoxDet &a, const BoxDet &b) {
        const float inter = box_intersection(a, b);
        return inter > 0.0f && inter / (box_area(a) + box_area(b) - inter + 1e-6f) > iou_thr;
    });
}

}  // namespace headcount
