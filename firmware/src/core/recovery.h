#pragma once

#include <cstdint>

#include "core/app_config.h"
#include "esp_attr.h"
#include "esp_system.h"
#include "esp_task_wdt.h"

namespace headcount {

enum class Status : uint8_t { IDLE, RECEIVING, INFERRING, SENDING };

// Kept in memory that survives a watchdog reset, but not a power loss. Updated during normal work, because no
// code can be relied on to run once the board freezes.
struct CrashRecord {
    uint32_t magic;
    uint32_t count;          // Crashes since power-on.
    Status stage;            // Current stage.
    Status crash_stage;      // Stage during the last crash.
    uint8_t crash_reason;    // Its esp_reset_reason_t.
};

namespace {

constexpr uint32_t CRASH_RECORD_MAGIC = 0x48454144;
RTC_NOINIT_ATTR CrashRecord g_crash_record;

}  // namespace

// Call first in setup(), before anything changes the stage. Records a crash and returns true if one caused this
// start.
bool init_crash_record() {
    const esp_reset_reason_t reason = esp_reset_reason();
    if (g_crash_record.magic != CRASH_RECORD_MAGIC || reason == ESP_RST_POWERON) {
        g_crash_record = {.magic = CRASH_RECORD_MAGIC};
    }
    const bool crashed = reason == ESP_RST_PANIC || reason == ESP_RST_INT_WDT || reason == ESP_RST_TASK_WDT ||
                         reason == ESP_RST_WDT;
    if (crashed) {
        g_crash_record.count++;
        g_crash_record.crash_stage = g_crash_record.stage;
        g_crash_record.crash_reason = static_cast<uint8_t>(reason);
    }
    g_crash_record.stage = Status::IDLE;
    return crashed;
}

const CrashRecord &crash_record() { return g_crash_record; }
void record_stage(Status stage) { g_crash_record.stage = stage; }

const char *stage_name(Status stage) {
    switch (stage) {
        case Status::IDLE: return "idle";
        case Status::RECEIVING: return "receiving";
        case Status::INFERRING: return "inference";
        case Status::SENDING: return "sending";
    }
    return "unknown";
}

// Makes the task watchdog restart the board if a watched task gets stuck. Idle tasks are not watched, because the
// model can keep both cores busy for seconds. The interrupt watchdog handles freezes that stop interrupts.
void configure_watchdog() {
    esp_task_wdt_config_t cfg = {};
    cfg.timeout_ms = WATCHDOG_TIMEOUT_MS;
    cfg.idle_core_mask = 0;
    cfg.trigger_panic = true;
    esp_task_wdt_reconfigure(&cfg);
}

// Call at the end of setup(). From then on, the main task must call feed_watchdog() while it makes progress.
void watch_this_task() { esp_task_wdt_add(nullptr); }
void feed_watchdog() { esp_task_wdt_reset(); }

}  // namespace headcount
