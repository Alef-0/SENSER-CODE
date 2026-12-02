// Each module is a single .h file containing its code, so this must stay the only .cpp in src/.
#include <Arduino.h>

#include "camera/camera.h"
#include "core/recovery.h"
#include "core/status_led.h"
#include "model/model.h"
#include "sdkconfig.h"
#include "usb/commands.h"

#if CONFIG_ESP32S3_DATA_CACHE_SIZE != 0x10000 || CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE != 64
#error "Wrong Arduino libraries: this firmware needs the 64 KB cache build. See firmware/instructions.txt."
#endif

void setup() {
    const bool crashed = headcount::init_crash_record();
    headcount::configure_watchdog();

    Serial.setRxBufferSize(32768);
    Serial.begin(SERIAL_BAUD);
    // Keep this order: it determines how SRAM and PSRAM are allocated.
    headcount::init_camera();
    headcount::load_partition_model();
    if (crashed) headcount::discard_input();
    headcount::watch_this_task();
    headcount::set_status(headcount::Status::IDLE);
}

void loop() {
    headcount::feed_watchdog();
    if (!Serial.available()) {
        headcount::update_status_led();
        delay(1);
        return;
    }
    headcount::handle_command(Serial.read());
    headcount::end_request();
}
