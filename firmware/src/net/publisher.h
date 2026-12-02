#pragma once

#include <Arduino.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "camera/camera.h"
#include "core/recovery.h"
#include "core/timing.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "pipeline/pipeline.h"
#include "sensor/bme280.h"

namespace headcount {

#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif
#ifndef WIFI_PASS
#define WIFI_PASS ""
#endif
#ifndef PUBLISH_BASE_URL
#define PUBLISH_BASE_URL ""
#endif
#ifndef PUBLISHER_ID
#define PUBLISHER_ID ""
#endif
#ifndef PUBLISHER_KEY
#define PUBLISHER_KEY ""
#endif
#ifndef SENSOR_INTERVAL_MS
#define SENSOR_INTERVAL_MS 5000
#endif
#ifndef CAMERA_INTERVAL_MS
#define CAMERA_INTERVAL_MS 30000
#endif

struct SensorPublishResult {
    bool attempted = false;
    bool ok = false;
    int http_code = 0;
    float upload_ms = 0.0f;
};

struct CameraPublishResult {
    bool attempted = false;
    bool image_ok = false;
    bool json_ok = false;
    int image_http = 0;
    int json_http = 0;
    float image_ms = 0.0f;
    float json_ms = 0.0f;
};

namespace {

constexpr uint32_t WIFI_CONNECT_TIMEOUT_MS = 15000;
constexpr uint32_t HTTP_TIMEOUT_MS = 10000;
constexpr uint32_t MIN_PUBLISH_INTERVAL_MS = 1000;

Preferences g_prefs;
std::string g_base_url;
std::string g_pub_id;
std::string g_pub_key;
uint32_t g_sensor_interval_ms = SENSOR_INTERVAL_MS;
uint32_t g_camera_interval_ms = CAMERA_INTERVAL_MS;
std::string g_serial_line;

std::string trim_trailing_slash(std::string url) {
    while (!url.empty() && url.back() == '/') url.pop_back();
    return url;
}

__attribute__((format(printf, 2, 3))) void appendf(std::string &out, const char *fmt, ...) {
    char buf[256];
    va_list args;
    va_start(args, fmt);
    const int n = vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n > 0) out.append(buf, static_cast<size_t>(n < static_cast<int>(sizeof(buf)) ? n : sizeof(buf) - 1));
}

int post_with_client(HTTPClient &http, WiFiClient &client, const std::string &url, const char *content_type,
                     const uint8_t *data, size_t len, bool reuse_after) {
    feed_watchdog();
    http.setReuse(reuse_after);
    if (!http.begin(client, url.c_str())) return -1;
    http.setTimeout(HTTP_TIMEOUT_MS);
    http.addHeader("Content-Type", content_type);
    http.addHeader("X-Publisher-Id", g_pub_id.c_str());
    http.addHeader("X-Publisher-Key", g_pub_key.c_str());
    http.addHeader("ngrok-skip-browser-warning", "true");
    const int code = http.POST(const_cast<uint8_t *>(data), len);
    http.end();
    feed_watchdog();
    return code;
}

std::string build_sensor_json(const Bme280Reading &sensor, uint32_t sensor_seq, float bme_ms) {
    std::string out;
    out.reserve(512);

    const std::string ip = WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "";
    appendf(out,
            "{\"ok\":true,\"type\":\"sensor\",\"publisher_id\":\"%s\",\"sensor_seq\":%lu,\"uptime_ms\":%lu,"
            "\"wifi_rssi_dbm\":%d,\"ip\":\"%s\",",
            g_pub_id.c_str(), static_cast<unsigned long>(sensor_seq), static_cast<unsigned long>(millis()),
            WiFi.status() == WL_CONNECTED ? WiFi.RSSI() : 0, ip.c_str());

    if (sensor.ok) {
        appendf(out,
                "\"sensor\":{\"type\":\"BME280\",\"ok\":true,\"temperature_c\":%.2f,\"humidity_pct\":%.2f,"
                "\"pressure_hpa\":%.2f,\"altitude_m\":%.2f,\"i2c_addr\":\"0x%02X\",\"reads\":%lu,\"chip_resets\":%lu},",
                sensor.temperature_c, sensor.humidity_pct, sensor.pressure_hpa, sensor.altitude_m,
                static_cast<unsigned>(sensor.i2c_addr), static_cast<unsigned long>(sensor.reads),
                static_cast<unsigned long>(sensor.chip_resets));
    } else {
        appendf(out,
                "\"sensor\":{\"type\":\"BME280\",\"ok\":false,\"temperature_c\":null,\"humidity_pct\":null,"
                "\"pressure_hpa\":null,\"altitude_m\":null,\"reads\":%lu,\"chip_resets\":%lu},",
                static_cast<unsigned long>(sensor.reads), static_cast<unsigned long>(sensor.chip_resets));
    }

    appendf(out,
            "\"timing_ms\":{\"sensor_read\":%.2f},"
            "\"memory\":{\"free_sram\":%u,\"free_psram\":%u}}",
            bme_ms, static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
    return out;
}

std::string build_camera_json(const FrameResult &res, uint32_t frame_seq, size_t jpeg_len, float image_upload_ms) {
    std::string out;
    out.reserve(2048 + res.boxes.size() * 48 + res.tiles.size() * 32);

    const std::string ip = WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "";
    appendf(out,
            "{\"ok\":true,\"type\":\"camera\",\"publisher_id\":\"%s\",\"frame_seq\":%lu,\"uptime_ms\":%lu,"
            "\"wifi_rssi_dbm\":%d,\"ip\":\"%s\","
            "\"image\":{\"width\":%d,\"height\":%d,\"format\":\"JPEG\",\"bytes\":%u,\"quality\":%d},"
            "\"head_count\":%u,",
            g_pub_id.c_str(), static_cast<unsigned long>(frame_seq), static_cast<unsigned long>(millis()),
            WiFi.status() == WL_CONNECTED ? WiFi.RSSI() : 0, ip.c_str(), res.width, res.height,
            static_cast<unsigned>(jpeg_len), camera_jpeg_quality(), static_cast<unsigned>(res.boxes.size()));

    out.append("\"boxes\":[");
    for (size_t i = 0; i < res.boxes.size(); ++i) {
        const auto &b = res.boxes[i];
        appendf(out, "%s[%.1f,%.1f,%.1f,%.1f,%.4f]", i ? "," : "", b.x1, b.y1, b.x2, b.y2, b.score);
    }
    out.append("],\"tiles\":[");
    for (size_t i = 0; i < res.tiles.size(); ++i) {
        const auto &t = res.tiles[i];
        appendf(out, "%s[%d,%d,%d,%d,%d]", i ? "," : "", t.x1, t.y1, t.x2, t.y2, t.is_overview ? 1 : 0);
    }

    appendf(out,
            "],\"timing_ms\":{\"capture_wait\":%.2f,\"jpeg_decode\":%.2f,\"preprocess\":%.2f,"
            "\"inference\":%.2f,\"postprocess\":%.2f,\"pipeline_total\":%.2f,\"image_upload\":%.2f},"
            "\"memory\":{\"free_sram\":%u,\"free_psram\":%u}}",
            res.capture.wait_ms, res.jpeg_dec_ms, res.pre_ms, res.inf_ms, res.dec_ms, res.total_ms, image_upload_ms,
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)));
    return out;
}

void save_publisher_prefs() {
    if (!g_prefs.begin("publisher", false)) return;
    g_prefs.putString("url", g_base_url.c_str());
    g_prefs.putString("id", g_pub_id.c_str());
    g_prefs.putString("key", g_pub_key.c_str());
    g_prefs.putUInt("sensor_int", g_sensor_interval_ms);
    g_prefs.putUInt("camera_int", g_camera_interval_ms);
    g_prefs.end();
}

void print_publisher_config() {
    Serial.printf("[CFG] URL='%s' ID='%s' SENSOR_INTERVAL=%lu ms CAMERA_INTERVAL=%lu ms WiFi=%s (%s, RSSI=%d dBm)\n",
                  g_base_url.c_str(), g_pub_id.c_str(), static_cast<unsigned long>(g_sensor_interval_ms),
                  static_cast<unsigned long>(g_camera_interval_ms),
                  WiFi.status() == WL_CONNECTED ? "OK" : "DISCONNECTED", WiFi.localIP().toString().c_str(),
                  WiFi.RSSI());
}

void handle_serial_line(const std::string &raw) {
    size_t start = 0;
    while (start < raw.size() && (raw[start] == ' ' || raw[start] == '\t' || raw[start] == '\r')) ++start;
    size_t end = raw.size();
    while (end > start && (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r')) --end;
    if (start >= end) return;
    const std::string line = raw.substr(start, end - start);

    if (line.rfind("URL ", 0) == 0) {
        g_base_url = trim_trailing_slash(line.substr(4));
        save_publisher_prefs();
        Serial.printf("[CFG] Saved URL='%s'\n", g_base_url.c_str());
    } else if (line.rfind("KEY ", 0) == 0) {
        g_pub_key = line.substr(4);
        save_publisher_prefs();
        Serial.println("[CFG] Saved new publisher key.");
    } else if (line.rfind("ID ", 0) == 0) {
        g_pub_id = line.substr(3);
        save_publisher_prefs();
        Serial.printf("[CFG] Saved ID='%s'\n", g_pub_id.c_str());
    } else if (line.rfind("SENSOR_INTERVAL ", 0) == 0) {
        const long ms = strtol(line.substr(16).c_str(), nullptr, 10);
        if (ms >= static_cast<long>(MIN_PUBLISH_INTERVAL_MS)) {
            g_sensor_interval_ms = static_cast<uint32_t>(ms);
            save_publisher_prefs();
            Serial.printf("[CFG] Saved SENSOR_INTERVAL=%lu ms\n", static_cast<unsigned long>(g_sensor_interval_ms));
        }
    } else if (line.rfind("CAMERA_INTERVAL ", 0) == 0) {
        const long ms = strtol(line.substr(16).c_str(), nullptr, 10);
        if (ms >= static_cast<long>(MIN_PUBLISH_INTERVAL_MS)) {
            g_camera_interval_ms = static_cast<uint32_t>(ms);
            save_publisher_prefs();
            Serial.printf("[CFG] Saved CAMERA_INTERVAL=%lu ms\n", static_cast<unsigned long>(g_camera_interval_ms));
        }
    } else if (line == "STATUS") {
        print_publisher_config();
    } else {
        Serial.println(
            "[CFG] Commands: URL <https://...>, KEY <secret>, ID <name>, SENSOR_INTERVAL <ms>, CAMERA_INTERVAL <ms>, STATUS");
    }
}

}  // namespace

// Connects (or reconnects) to the configured WiFi network.
bool ensure_wifi_connected() {
    if (WiFi.status() == WL_CONNECTED) return true;
    if (strlen(WIFI_SSID) == 0) {
        Serial.println("[WIFI] No WIFI_SSID configured. Set WIFI_SSID/WIFI_PASS in .env and rebuild.");
        return false;
    }
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    Serial.printf("[WIFI] Connecting to '%s'...\n", WIFI_SSID);
    const uint32_t t0 = millis();
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    while (WiFi.status() != WL_CONNECTED && (millis() - t0) < WIFI_CONNECT_TIMEOUT_MS) {
        feed_watchdog();
        delay(250);
    }
    if (WiFi.status() != WL_CONNECTED) {
        Serial.printf("[WIFI] Failed (status=%d) after %lu ms\n", static_cast<int>(WiFi.status()),
                      static_cast<unsigned long>(millis() - t0));
        return false;
    }
    Serial.printf("[WIFI] Connected in %lu ms | IP=%s | RSSI=%d dBm\n", static_cast<unsigned long>(millis() - t0),
                  WiFi.localIP().toString().c_str(), WiFi.RSSI());
    return true;
}

// Loads publisher settings (build flags override NVS when non-empty) and connects to WiFi.
bool init_publisher() {
    g_base_url = trim_trailing_slash(PUBLISH_BASE_URL);
    g_pub_id = PUBLISHER_ID;
    g_pub_key = PUBLISHER_KEY;
    g_sensor_interval_ms = SENSOR_INTERVAL_MS;
    g_camera_interval_ms = CAMERA_INTERVAL_MS;

    if (g_prefs.begin("publisher", true)) {
        if (g_base_url.empty()) {
            const String saved_url = g_prefs.getString("url", "");
            if (saved_url.length() > 0) g_base_url = trim_trailing_slash(saved_url.c_str());
        }
        const String saved_id = g_prefs.getString("id", "");
        if (saved_id.length() > 0) g_pub_id = saved_id.c_str();
        const String saved_key = g_prefs.getString("key", "");
        if (saved_key.length() > 0) g_pub_key = saved_key.c_str();
        const uint32_t saved_sensor_int = g_prefs.getUInt("sensor_int", 0);
        if (saved_sensor_int >= MIN_PUBLISH_INTERVAL_MS) g_sensor_interval_ms = saved_sensor_int;
        const uint32_t saved_camera_int = g_prefs.getUInt("camera_int", 0);
        if (saved_camera_int >= MIN_PUBLISH_INTERVAL_MS) g_camera_interval_ms = saved_camera_int;
        g_prefs.end();
    }

    const bool ok = ensure_wifi_connected();
    print_publisher_config();
    if (g_base_url.empty()) {
        Serial.println("[CFG] No PUBLISH_BASE_URL set yet. Set it in .env or send 'URL https://<your-site>.ngrok-free.app' over Serial.");
    }
    if (g_pub_id.empty() || g_pub_key.empty()) {
        Serial.println("[CFG] Missing PUBLISHER_ID or PUBLISHER_KEY. Set them in .env or send 'ID ...' / 'KEY ...' over Serial.");
    }
    return ok;
}

// Reads runtime configuration commands from USB Serial without blocking.
void poll_serial_config() {
    while (Serial.available()) {
        const char ch = static_cast<char>(Serial.read());
        if (ch == '\n') {
            handle_serial_line(g_serial_line);
            g_serial_line.clear();
        } else if (g_serial_line.size() < 256) {
            g_serial_line.push_back(ch);
        }
    }
}

uint32_t sensor_interval_ms() { return g_sensor_interval_ms; }
uint32_t camera_interval_ms() { return g_camera_interval_ms; }
bool has_publish_url() { return !g_base_url.empty(); }

// Publishes the latest BME280 sensor JSON to <base>/Sensor.
SensorPublishResult publish_sensor_json(const Bme280Reading &sensor, uint32_t sensor_seq, float bme_ms) {
    SensorPublishResult out;
    if (g_base_url.empty() || !ensure_wifi_connected()) return out;
    out.attempted = true;

    const bool is_https = g_base_url.rfind("https://", 0) == 0;
    HTTPClient http;
    WiFiClient plain_client;
    WiFiClientSecure tls_client;
    if (is_https) tls_client.setInsecure();
    WiFiClient &client = is_https ? static_cast<WiFiClient &>(tls_client) : plain_client;

    const std::string json = build_sensor_json(sensor, sensor_seq, bme_ms);
    int64_t t = esp_timer_get_time();
    out.http_code = post_with_client(http, client, g_base_url + "/Sensor", "application/json",
                                     reinterpret_cast<const uint8_t *>(json.data()), json.size(), false);
    out.upload_ms = lap_ms(t);
    out.ok = out.http_code >= 200 && out.http_code < 300;
    client.stop();
    return out;
}

// Publishes the latest SXGA JPEG to <base>/Image and camera/detection JSON to <base>/Camera.
CameraPublishResult publish_camera_and_json(const FrameResult &res, uint32_t frame_seq, const uint8_t *jpg,
                                            size_t jpg_len) {
    CameraPublishResult out;
    if (g_base_url.empty() || !ensure_wifi_connected()) return out;
    out.attempted = true;

    const bool is_https = g_base_url.rfind("https://", 0) == 0;
    HTTPClient http;
    WiFiClient plain_client;
    WiFiClientSecure tls_client;
    if (is_https) tls_client.setInsecure();
    WiFiClient &client = is_https ? static_cast<WiFiClient &>(tls_client) : plain_client;

    int64_t t = esp_timer_get_time();
    out.image_http = post_with_client(http, client, g_base_url + "/Image", "image/jpeg", jpg, jpg_len, true);
    out.image_ms = lap_ms(t);
    out.image_ok = out.image_http >= 200 && out.image_http < 300;

    const std::string json = build_camera_json(res, frame_seq, jpg_len, out.image_ms);
    t = esp_timer_get_time();
    out.json_http = post_with_client(http, client, g_base_url + "/Camera", "application/json",
                                     reinterpret_cast<const uint8_t *>(json.data()), json.size(), false);
    out.json_ms = lap_ms(t);
    out.json_ok = out.json_http >= 200 && out.json_http < 300;
    client.stop();
    return out;
}

}  // namespace headcount
