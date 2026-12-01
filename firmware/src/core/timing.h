#pragma once

#include <cstdint>

#include "esp_timer.h"

namespace headcount {

// Returns the milliseconds since `start` and moves `start` to now, so consecutive stages can be timed.
inline float lap_ms(int64_t &start) {
    const int64_t now = esp_timer_get_time();
    const float ms = static_cast<float>(now - start) / 1000.0f;
    start = now;
    return ms;
}

}  // namespace headcount
