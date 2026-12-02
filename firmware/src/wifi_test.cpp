// Standalone WiFi & connectivity test, plus SRAM check alongside camera and ESP-DL model.
#include <Arduino.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>

#include "camera/camera.h"
#include "esp_heap_caps.h"
#include "model/model.h"
#include "sdkconfig.h"

#if CONFIG_ESP32S3_DATA_CACHE_SIZE != 0x10000 || CONFIG_ESP32S3_DATA_CACHE_LINE_SIZE != 64
#error "Wrong Arduino libraries: this firmware needs the 64 KB cache build. See firmware/instructions.txt."
#endif

namespace {

#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif
#ifndef WIFI_PASS
#define WIFI_PASS ""
#endif
#ifndef WIFI_TEST_URL
#define WIFI_TEST_URL ""
#endif

constexpr uint32_t WIFI_TIMEOUT_MS = 20000;

void print_mem(const char *label) {
    Serial.printf("[MEM] %-20s | SRAM free: %6u B (largest %6u B) | PSRAM free: %7u B\n", label,
                  static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
                  static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)),
                  static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
}

bool connect_wifi() {
    if (strlen(WIFI_SSID) == 0) {
        Serial.println("No WIFI_SSID configured. Set WIFI_SSID/WIFI_PASS in .env and rebuild.");
        return false;
    }
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    Serial.printf("Connecting to WiFi SSID '%s'...\n", WIFI_SSID);
    const uint32_t t0 = millis();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    while (WiFi.status() != WL_CONNECTED && (millis() - t0) < WIFI_TIMEOUT_MS) {
        delay(250);
        Serial.print('.');
    }
    Serial.println();
    if (WiFi.status() != WL_CONNECTED) {
        Serial.printf("WiFi FAILED (status=%d) after %lu ms\n", static_cast<int>(WiFi.status()),
                      static_cast<unsigned long>(millis() - t0));
        return false;
    }
    Serial.printf("WiFi CONNECTED in %lu ms!\n", static_cast<unsigned long>(millis() - t0));
    Serial.printf("  IP:      %s\n", WiFi.localIP().toString().c_str());
    Serial.printf("  Gateway: %s\n", WiFi.gatewayIP().toString().c_str());
    Serial.printf("  DNS:     %s\n", WiFi.dnsIP().toString().c_str());
    Serial.printf("  RSSI:    %d dBm\n", WiFi.RSSI());
    return true;
}

void probe_http(const char *url, bool use_tls) {
    const uint32_t t0 = millis();
    HTTPClient http;
    WiFiClient plain_client;
    WiFiClientSecure tls_client;
    bool began = false;
    if (use_tls) {
        tls_client.setInsecure();
        began = http.begin(tls_client, url);
    } else {
        began = http.begin(plain_client, url);
    }
    if (!began) {
        Serial.printf("  [PROBE] %s -> begin() failed\n", url);
        return;
    }
    http.setTimeout(8000);
    http.setFollowRedirects(HTTPC_DISABLE_FOLLOW_REDIRECTS);
    http.addHeader("ngrok-skip-browser-warning", "true");
    const int code = http.GET();
    const uint32_t dt = millis() - t0;
    const String loc = http.getLocation();
    Serial.printf("  [PROBE] %s -> HTTP %d (%lu ms)", url, code, static_cast<unsigned long>(dt));
    if (loc.length() > 0) {
        Serial.printf(" | Redirect: %s", loc.c_str());
    }
    if (code < 0) {
        Serial.printf(" | err: %s", http.errorToString(code).c_str());
    }
    Serial.println();
    http.end();
}

}  // namespace

void setup() {
    Serial.begin(SERIAL_BAUD);
    const uint32_t start_ms = millis();
    while (!Serial && (millis() - start_ms) < 3000) {
        delay(10);
    }
    delay(200);
    Serial.println("\n=== ESP32-S3 WiFi + Memory Test ===");
    print_mem("boot");

    const bool cam_ok = headcount::init_camera();
    Serial.printf("Camera init: %s (%s)\n", cam_ok ? "OK" : "FAILED", headcount::camera_error());
    print_mem("after camera");

    const bool model_ok = headcount::load_partition_model();
    Serial.printf("Model load:  %s (%s)\n", model_ok ? "OK" : "FAILED",
                  headcount::model_error() ? headcount::model_error() : "ready");
    print_mem("after model");

    if (connect_wifi()) {
        print_mem("after wifi");
        IPAddress ip;
        if (WiFi.hostByName("ngrok.com", ip)) {
            Serial.printf("  [DNS] ngrok.com -> %s\n", ip.toString().c_str());
        } else {
            Serial.println("  [DNS] ngrok.com lookup FAILED");
        }
        // Check captive portal / plain HTTP internet access.
        probe_http("http://clients3.google.com/generate_204", false);
        // Check HTTPS TLS handshake + SRAM headroom.
        probe_http("https://clients3.google.com/generate_204", true);
        if (strlen(WIFI_TEST_URL) > 0) {
            const bool is_https = strncmp(WIFI_TEST_URL, "https://", 8) == 0;
            probe_http(WIFI_TEST_URL, is_https);
        }
        print_mem("after probes");
    }
    Serial.println("=== WiFi Test Complete ===");
}

void loop() {
    static uint32_t last_ms = 0;
    if (millis() - last_ms >= 5000) {
        last_ms = millis();
        Serial.printf("[STATUS] WiFi=%d IP=%s RSSI=%d dBm SRAM=%u\n", static_cast<int>(WiFi.status()),
                      WiFi.localIP().toString().c_str(), WiFi.RSSI(),
                      static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)));
    }
    delay(50);
}
