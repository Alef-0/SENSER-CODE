#pragma once

#include <Arduino.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/recovery.h"
#include "freertos/FreeRTOS.h"
#include "hal/usb_serial_jtag_ll.h"

namespace headcount {

namespace {

bool g_direct_rx = false;
portMUX_TYPE g_direct_rx_mux = portMUX_INITIALIZER_UNLOCKED;

}  // namespace

// While this exists, read_exact() reads the USB hardware buffer directly. Arduino's driver queues each received
// byte separately, which limits uploads to about 240 KB/s. Nothing is lost if reading falls behind: the hardware
// makes the PC wait while its 64-byte buffer is full. Create it only on the core that called Serial.begin(),
// because the USB interrupt runs there and changes the same register.
class DirectRx {
public:
    DirectRx() { enable(true); }
    ~DirectRx() { enable(false); }  // A packet that is already waiting triggers the interrupt immediately.
    DirectRx(const DirectRx &) = delete;
    DirectRx &operator=(const DirectRx &) = delete;

private:
    static void enable(bool direct) {
        portENTER_CRITICAL(&g_direct_rx_mux);
        if (direct) {
            usb_serial_jtag_ll_disable_intr_mask(USB_SERIAL_JTAG_INTR_SERIAL_OUT_RECV_PKT);
        } else {
            usb_serial_jtag_ll_ena_intr_mask(USB_SERIAL_JTAG_INTR_SERIAL_OUT_RECV_PKT);
        }
        g_direct_rx = direct;
        portEXIT_CRITICAL(&g_direct_rx_mux);
    }
};

// Reads up to n bytes without waiting. Bytes Arduino had already queued come first.
size_t read_available(uint8_t *dst, size_t n) {
    const size_t queued = std::max(0, Serial.available());
    if (queued > 0) return Serial.read(dst, std::min(queued, n));
    return g_direct_rx ? usb_serial_jtag_ll_read_rxfifo(dst, n) : 0;
}

// Reads n bytes; fails if no data arrives for timeout_ms.
bool read_exact(void *dst, size_t n, uint32_t timeout_ms) {
    uint8_t *out = static_cast<uint8_t *>(dst);
    feed_watchdog();
    uint32_t last = millis();
    while (n > 0) {
        const size_t got = read_available(out, n);
        if (got > 0) {
            out += got;
            n -= got;
            const uint32_t now = millis();
            if (now != last) feed_watchdog();  // At most once per ms, so it does not slow uploads.
            last = now;
        } else {
            if (millis() - last > timeout_ms) return false;
            if (!g_direct_rx) delayMicroseconds(100);  // Packets arrive about every 50 us, so direct reads don't wait.
        }
    }
    return true;
}

// Discards input until none arrives for 50 ms. After a crash, the rest of an interrupted upload may still be
// waiting, and its bytes would be read as commands.
void discard_input() {
    for (uint32_t last = millis(); millis() - last < 50; delay(1)) {
        while (Serial.read() >= 0) last = millis();
    }
}

// Waits for `expected` and consumes it. Any other byte is left unread, because it may start a new command.
bool wait_for_byte(uint8_t expected, uint32_t timeout_ms) {
    const uint32_t start = millis();
    while (Serial.available() <= 0) {
        if (millis() - start > timeout_ms) return false;
        delay(1);
    }
    if (Serial.peek() != expected) return false;
    Serial.read();
    return true;
}

// Writes n bytes; fails if no data can be sent for timeout_ms.
bool write_all(const uint8_t *src, size_t n, uint32_t timeout_ms) {
    constexpr size_t CHUNK = 4096;
    feed_watchdog();
    uint32_t last = millis();
    while (n > 0) {
        const size_t sent = Serial.write(src, std::min(CHUNK, n));
        if (sent > 0) {
            src += sent;
            n -= sent;
            last = millis();
            feed_watchdog();
        } else {
            if (millis() - last > timeout_ms) return false;
            delayMicroseconds(200);
        }
    }
    Serial.flush();
    return true;
}

}  // namespace headcount
