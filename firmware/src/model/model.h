#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <vector>

#include "dl_model_base.hpp"
#include "model/preprocess.h"

namespace headcount {

constexpr int REG_MAX = 16;               // Distance bins per box side.
constexpr int BOX_CHANNELS = 4 * REG_MAX;

// Raw box and class outputs of one detection scale (1 x h x w x channels, h == w, INT8 or INT16).
struct HeadPair {
    dl::TensorBase *box = nullptr;
    dl::TensorBase *cls = nullptr;
    int h = 0;
    int w = 0;
    int stride = 0;
};

struct ModelInfo {
    bool param_copy = false;  // True if the weights were copied out of flash.
    size_t psram = 0;
    size_t sram = 0;
};

namespace {

dl::Model *g_model = nullptr;
ModelInfo g_model_info;
std::vector<HeadPair> g_heads;
const char *g_model_err = "Model not loaded";  // nullptr only once every load check has passed.

// Loads the "model" partition, copying the weights out of flash if possible. Returns nullptr on failure.
dl::Model *open_model() {
    for (const bool copy : {true, false}) {
        auto *model = new dl::Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION, 0,
                                    dl::MEMORY_MANAGER_GREEDY, nullptr, copy);
        if (model->get_input() && !model->get_outputs().empty()) {
            g_model_info.param_copy = copy;
            return model;
        }
        delete model;
    }
    return nullptr;
}

// Pairs box and class outputs by grid height, largest grid first. Returns an error, or nullptr on success.
const char *match_heads() {
    std::map<int, HeadPair, std::greater<int>> by_height;
    for (const auto &[name, t] : g_model->get_outputs()) {
        if (!t || t->shape.size() != 4) continue;
        const int channels = t->shape[3];
        if (channels != BOX_CHANNELS && channels != 1) continue;
        if ((t->dtype != dl::DATA_TYPE_INT8 && t->dtype != dl::DATA_TYPE_INT16) || t->exponent.is_per_channel()) {
            return "Expected INT8 or INT16 outputs with one scale per tensor";
        }
        const int size = t->shape[1];
        if (size <= 0 || t->shape[2] != size || model_imgsz() % size != 0) {
            return "Expected square output grids that divide the input size evenly";
        }
        HeadPair &head = by_height[size];
        head.h = head.w = size;
        (channels == 1 ? head.cls : head.box) = t;
    }
    g_heads.clear();
    for (auto &[height, head] : by_height) {
        if (!head.box || !head.cls) return "One output scale is missing its box or class output";
        head.stride = model_imgsz() / height;
        g_heads.push_back(head);
    }
    return g_heads.empty() ? "No box/class outputs found" : nullptr;
}

}  // namespace

// Loads the .espdl from the "model" partition and prepares preprocessing for it.
bool load_partition_model() {
    g_model = open_model();
    if (!g_model) {
        g_model_err = "Failed to load .espdl from 'model' partition";
        return false;
    }
    g_model_err = init_input(g_model->get_input());
    if (g_model_err) return false;

    // "total" already includes the other entries, so adding them all would count memory twice.
    const auto total = g_model->get_memory_info()["total"];
    g_model_info.psram = total.psram;
    g_model_info.sram = total.internal;

    g_model_err = match_heads();
    return g_model_err == nullptr;
}

// Returns why the model cannot be used, or nullptr if it is ready.
const char *model_error() { return g_model_err; }
void run_model(dl::runtime_mode_t mode) { g_model->run(mode); }

const std::vector<HeadPair> &model_heads() { return g_heads; }
const ModelInfo &model_info() { return g_model_info; }

}  // namespace headcount
