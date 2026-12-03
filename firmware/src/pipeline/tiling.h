#pragma once

// Plain C++20 with no ESP dependencies, so it can also be compiled and tested on a PC.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "core/app_config.h"
#include "core/boxes.h"
#include "core/types.h"

namespace headcount {

namespace {

// All ratios below are relative to the frame size.
constexpr float SMALL_HEAD_RATIO = 0.10f;    // Smaller heads need a zoom pass.
constexpr float UNSURE_SCORE = 0.45f;        // So do heads scoring below this.
constexpr float MIN_AISLE_RATIO = 0.22f;     // Horizontal gap that splits heads into two clusters.
constexpr float ROI_PAD_X = 0.08f;
constexpr float ROI_PAD_Y = 0.10f;
constexpr float SINGLE_TILE_RATIO = 0.45f;   // One or two heads in a region this small need only one tile.
constexpr int MIN_ROI_SIZE = 64;             // Pixels.
constexpr int MIN_TILE_SIZE = 16;            // Pixels.

struct Range {
    int start;
    int end;
    int size() const { return end - start; }
};

inline int round_int(float v) { return static_cast<int>(lroundf(v)); }

// Pads [lo, hi] by `pad`, then widens it to at least `min_size`, staying inside [0, limit].
Range pad_range(float lo, float hi, float pad, int limit, int min_size) {
    Range r = {std::max(0, round_int(lo - pad)), std::min(limit, round_int(hi + pad))};
    if (r.size() < min_size) {
        const float center = 0.5f * (r.start + r.end);
        r.start = std::clamp(round_int(center - 0.5f * min_size), 0, limit - min_size);
        r.end = r.start + min_size;
    }
    return r;
}

// Splits a range into `count` equal parts that overlap by TILE_OVERLAP.
std::vector<Range> split_range(const Range &r, int count) {
    if (count <= 1) return {r};
    const int part = std::min(r.size(), std::max(MIN_TILE_SIZE, round_int(r.size() / (count - (count - 1) * TILE_OVERLAP))));
    std::vector<Range> parts;
    for (int i = 0; i < count; ++i) {
        const int start = r.start + round_int(i * static_cast<float>(r.size() - part) / (count - 1));
        parts.push_back({start, std::min(r.end, start + part)});
    }
    return parts;
}

// Picks {columns, rows} for a region. The total never exceeds max_tiles.
std::pair<int, int> choose_grid(float aspect, size_t head_count, int max_tiles) {
    if (aspect >= 2.2f) return {std::min(4, max_tiles), 1};
    if (aspect >= 1.5f && head_count <= 10) return {std::min(3, max_tiles), 1};
    if (max_tiles >= 4) return {2, 2};
    if (max_tiles == 2 && aspect < 1.0f) return {1, 2};
    return {max_tiles, 1};
}

// Returns the padded region {x, y} around one non-empty cluster of heads.
std::pair<Range, Range> cluster_roi(std::span<const BoxDet> heads, int width, int height) {
    BoxDet bounds = heads[0];
    for (const auto &b : heads) {
        bounds.x1 = std::min(bounds.x1, b.x1);
        bounds.y1 = std::min(bounds.y1, b.y1);
        bounds.x2 = std::max(bounds.x2, b.x2);
        bounds.y2 = std::max(bounds.y2, b.y2);
    }
    const int min_roi = std::min({MIN_ROI_SIZE, width, height});
    return {pad_range(bounds.x1, bounds.x2, ROI_PAD_X * width, width, min_roi),
            pad_range(bounds.y1, bounds.y2, ROI_PAD_Y * height, height, min_roi)};
}

std::vector<TileWindow> split_roi(const Range &roi_x, const Range &roi_y, int cols, int rows) {
    std::vector<TileWindow> windows;
    for (const Range &y : split_range(roi_y, rows)) {
        for (const Range &x : split_range(roi_x, cols)) windows.push_back({x.start, y.start, x.end, y.end, false});
    }
    return windows;
}

// Returns zoom windows covering one non-empty cluster of heads.
std::vector<TileWindow> cover_cluster(std::span<const BoxDet> heads, int width, int height, int max_tiles) {
    const auto [roi_x, roi_y] = cluster_roi(heads, width, height);
    if (heads.size() <= 2 && std::max(roi_x.size(), roi_y.size()) <= SINGLE_TILE_RATIO * std::max(width, height)) {
        return {{roi_x.start, roi_y.start, roi_x.end, roi_y.end, false}};
    }

    const float aspect = static_cast<float>(roi_x.size()) / roi_y.size();
    const auto [cols, rows] = choose_grid(aspect, heads.size(), max_tiles);
    return split_roi(roi_x, roi_y, cols, rows);
}

// Tiles of imgsz pixels, overlapping by TILE_OVERLAP, needed to cover `size` pixels.
int native_count(int size, int imgsz) {
    const float step = imgsz * (1.0f - TILE_OVERLAP);
    return size <= imgsz ? 1 : static_cast<int>(ceilf((size - imgsz) / step)) + 1;
}

// Picks {columns, rows} with min_tiles to max_tiles tiles: full resolution if that fits, otherwise the smallest,
// squarest tiles. A region that needs fewer than min_tiles gets exactly min_tiles.
std::pair<int, int> choose_proportional_grid(int roi_w, int roi_h, int imgsz, int min_tiles, int max_tiles) {
    const int native_cols = native_count(roi_w, imgsz), native_rows = native_count(roi_h, imgsz);
    const int native = native_cols * native_rows;
    if (native >= min_tiles && native <= max_tiles) return {native_cols, native_rows};
    const int cap = native < min_tiles ? min_tiles : max_tiles;
    const auto tile_size = [](int size, int count) { return size / (count - (count - 1) * 0.2); };
    static_assert(TILE_OVERLAP == 0.2f);  // Uses double, like webcam_viewer.py, so close choices match.

    std::pair<int, int> best = {1, 1};
    std::tuple<double, double, int> best_key = {INFINITY, INFINITY, 1};
    for (int cols = 1; cols <= std::min(cap, std::max(native_cols, min_tiles)); ++cols) {
        for (int rows = 1; rows <= std::min(cap / cols, std::max(native_rows, min_tiles)); ++rows) {
            if (cols * rows < min_tiles) continue;
            const double w = tile_size(roi_w, cols), h = tile_size(roi_h, rows);
            const std::tuple<double, double, int> key = {std::round(std::max(w, h) * 10),
                                                         std::round(std::fabs(std::log(w / h)) * 1000), cols * rows};
            if (key < best_key) {
                best_key = key;
                best = {cols, rows};
            }
        }
    }
    return best;
}

// Heads that need a zoom. If a wide aisle splits them, they are sorted by x and the first left_count are to its
// left; otherwise left_count is 0.
struct ZoomHeads {
    std::vector<BoxDet> heads;
    size_t left_count = 0;
};

ZoomHeads find_zoom_heads(const std::vector<BoxDet> &boxes, int width, int height, bool allow_split) {
    const float small_side = SMALL_HEAD_RATIO * std::max(width, height);
    std::vector<BoxDet> heads;
    for (const auto &b : boxes) {
        if (box_long_side(b) < small_side || b.score < UNSURE_SCORE) heads.push_back(b);
    }
    if (heads.empty()) {
        if (boxes.size() <= 3) return {};
        heads = boxes;
    }
    if (!allow_split) return {std::move(heads)};

    // Find the widest empty vertical aisle.
    std::sort(heads.begin(), heads.end(), [](const BoxDet &a, const BoxDet &b) { return a.x1 < b.x1; });
    float right_edge = heads[0].x2, best_gap = 0.0f;
    size_t left_count = 0;
    for (size_t i = 1; i < heads.size(); ++i) {
        const float gap = heads[i].x1 - right_edge;
        if (gap > best_gap) {
            best_gap = gap;
            left_count = i;
        }
        right_edge = std::max(right_edge, heads[i].x2);
    }
    if (best_gap < MIN_AISLE_RATIO * width) left_count = 0;
    return {std::move(heads), left_count};
}

}  // namespace

// Chooses up to max_tiles zoom windows around the overview boxes that are small or uncertain. Used by 'C'.
std::vector<TileWindow> compute_guided_roi_windows(const std::vector<BoxDet> &boxes, int width, int height,
                                                   int max_tiles) {
    if (boxes.empty() || max_tiles <= 0) return {};
    const auto [heads, left_count] = find_zoom_heads(boxes, width, height, max_tiles >= 2);
    if (heads.empty()) return {};
    const std::span<const BoxDet> all(heads);
    if (left_count == 0) return cover_cluster(all, width, height, max_tiles);

    // Cover each side of the aisle separately, sharing the tiles by head count.
    const int left_tiles = std::clamp(round_int(max_tiles * static_cast<float>(left_count) / all.size()), 1, max_tiles - 1);
    auto windows = cover_cluster(all.first(left_count), width, height, left_tiles);
    const auto right = cover_cluster(all.subspan(left_count), width, height, max_tiles - left_tiles);
    windows.insert(windows.end(), right.begin(), right.end());
    return windows;
}

// Chooses zoom windows whose number and shape depend on the region's size. Used by 'F'; keep it in sync with
// plan_zoom_windows() in webcam_viewer.py. UNLIMITED_TILES covers the region at full resolution.
std::vector<TileWindow> plan_proportional_windows(const std::vector<BoxDet> &boxes, int width, int height,
                                                  int max_tiles, int imgsz) {
    if (boxes.empty() || max_tiles <= 0) return {};
    const auto [heads, left_count] = find_zoom_heads(boxes, width, height, true);
    if (heads.empty()) return {};
    const bool unlimited = max_tiles == UNLIMITED_TILES;
    const int total = std::max(MIN_PROPORTIONAL_TILES, max_tiles);

    const auto cover = [&](std::span<const BoxDet> cluster, int min_tiles, int budget) {
        const auto [roi_x, roi_y] = cluster_roi(cluster, width, height);
        const int max_count = unlimited ? std::max(min_tiles, native_count(roi_x.size(), imgsz) *
                                                                  native_count(roi_y.size(), imgsz))
                                        : budget;
        const auto [cols, rows] = choose_proportional_grid(roi_x.size(), roi_y.size(), imgsz, min_tiles, max_count);
        return split_roi(roi_x, roi_y, cols, rows);
    };
    const std::span<const BoxDet> all(heads);
    if (left_count == 0) return cover(all, MIN_PROPORTIONAL_TILES, total);

    // Share the tiles by head count. nearbyint() rounds halves to even, like Python.
    const int left_budget =
        std::clamp(static_cast<int>(std::nearbyint(total * static_cast<double>(left_count) / all.size())), 1, total - 1);
    const int right_budget = total - left_budget;
    const int min_left =
        unlimited ? 2 : std::min(left_budget, std::max(1, MIN_PROPORTIONAL_TILES - right_budget));
    const int min_right = unlimited ? 2 : std::min(right_budget, std::max(1, MIN_PROPORTIONAL_TILES - min_left));
    auto windows = cover(all.first(left_count), min_left, left_budget);
    const auto right = cover(all.subspan(left_count), min_right, right_budget);
    windows.insert(windows.end(), right.begin(), right.end());
    return windows;
}

// Converts boxes from model-input pixels to frame pixels.
void unletterbox_boxes(std::vector<BoxDet> &boxes, const LetterboxMeta &m, const TileWindow &win) {
    const float inv_scale = 1.0f / m.scale;
    const auto map_x = [&](float x) {
        return std::clamp((x - m.pad_x) * inv_scale, 0.0f, static_cast<float>(win.width())) + win.x1;
    };
    const auto map_y = [&](float y) {
        return std::clamp((y - m.pad_y) * inv_scale, 0.0f, static_cast<float>(win.height())) + win.y1;
    };
    for (auto &b : boxes) {
        b.x1 = map_x(b.x1);
        b.y1 = map_y(b.y1);
        b.x2 = map_x(b.x2);
        b.y2 = map_y(b.y2);
        if (b.has_face) {
            for (auto &kp : b.kpts) {
                kp.x = map_x(kp.x);
                kp.y = map_y(kp.y);
            }
        }
    }
}

// Removes large boxes cut off by an inner tile edge; the overview or a neighboring tile sees the whole head.
void filter_seam_fragments(std::vector<BoxDet> &boxes, const TileWindow &win, int frame_w, int frame_h) {
    const float margin_x = std::max(3.0f, 0.015f * win.width());
    const float margin_y = std::max(3.0f, 0.015f * win.height());
    const float size_cut = 0.14f * std::max(frame_w, frame_h);
    std::erase_if(boxes, [&](const BoxDet &b) {
        const bool touches_seam = (win.x1 > 0 && b.x1 <= win.x1 + margin_x) ||
                                  (win.x2 < frame_w && b.x2 >= win.x2 - margin_x) ||
                                  (win.y1 > 0 && b.y1 <= win.y1 + margin_y) ||
                                  (win.y2 < frame_h && b.y2 >= win.y2 - margin_y);
        return touches_seam && box_long_side(b) >= size_cut;
    });
}

// Merges boxes from all passes, also dropping a box mostly contained in a better one (IoS: overlap / smaller area).
std::vector<BoxDet> merge_boxes_nms_ios(std::vector<BoxDet> boxes, float iou_thr, float ios_thr, int max_det) {
    return greedy_nms(std::move(boxes), max_det, [=](const BoxDet &a, const BoxDet &b) {
        const float inter = box_intersection(a, b);
        if (inter <= 0.0f) return false;
        const float area_a = std::max(1.0f, box_area(a));
        const float area_b = std::max(1.0f, box_area(b));
        return inter / (area_a + area_b - inter + 1e-6f) >= iou_thr ||
               inter / (std::min(area_a, area_b) + 1e-6f) >= ios_thr;
    });
}

}  // namespace headcount
