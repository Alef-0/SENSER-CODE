#pragma once

#include <Arduino.h>
#include <cstdint>

#include "core/app_config.h"
#include "core/recovery.h"

namespace headcount {

namespace {

Status g_status = Status::IDLE;
uint32_t g_request_end_ms = 0;

}  // namespace

// Records the current stage and shows it on the RGB LED: red = receiving, yellow = inference, green = sending, off = idle.
void set_status(Status status) {
    constexpr uint8_t ON = LED_BRIGHTNESS;
    g_status = status;
    record_stage(status);
    feed_watchdog();
    switch (status) {
        case Status::IDLE: return rgbLedWrite(RGB_BUILTIN, 0, 0, 0);
        case Status::RECEIVING: return rgbLedWrite(RGB_BUILTIN, ON, 0, 0);
        case Status::INFERRING: return rgbLedWrite(RGB_BUILTIN, ON / 2, ON / 2, 0);
        case Status::SENDING: return rgbLedWrite(RGB_BUILTIN, 0, ON, 0);
    }
}

// Call after each command. The last color stays on for LED_HOLD_MS, because most replies are too short to see.
void end_request() { g_request_end_ms = millis(); }

// Call while idle: turns the LED off once LED_HOLD_MS has passed.
void update_status_led() {
    if (g_status != Status::IDLE && millis() - g_request_end_ms >= LED_HOLD_MS) set_status(Status::IDLE);
}

}  // namespace headcount
