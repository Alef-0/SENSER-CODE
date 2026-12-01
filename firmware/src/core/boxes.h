#pragma once

// Plain C++ with no ESP dependencies, so it can also be compiled and tested on a PC.

#include <algorithm>
#include <cstddef>
#include <vector>

#include "core/types.h"

namespace headcount {

inline float box_area(const BoxDet &b) { return (b.x2 - b.x1) * (b.y2 - b.y1); }
inline float box_long_side(const BoxDet &b) { return std::max(b.x2 - b.x1, b.y2 - b.y1); }

inline float box_intersection(const BoxDet &a, const BoxDet &b) {
    const float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    const float h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    return std::max(0.0f, w) * std::max(0.0f, h);
}

// Keeps boxes from best to worst score, skipping any for which is_duplicate(box, kept_box) is true.
template <typename IsDuplicate>
std::vector<BoxDet> greedy_nms(std::vector<BoxDet> boxes, size_t max_det, IsDuplicate is_duplicate) {
    std::sort(boxes.begin(), boxes.end(), [](const BoxDet &a, const BoxDet &b) { return a.score > b.score; });
    std::vector<BoxDet> kept;
    kept.reserve(std::min(boxes.size(), max_det));
    for (const auto &box : boxes) {
        if (kept.size() >= max_det) break;
        const bool duplicate = std::any_of(kept.begin(), kept.end(),
                                           [&](const BoxDet &k) { return is_duplicate(box, k); });
        if (!duplicate) kept.push_back(box);
    }
    return kept;
}

}  // namespace headcount
