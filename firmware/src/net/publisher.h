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
#include "model/model.h"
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
static_assert(SENSOR_INTERVAL_MS < CAMERA_INTERVAL_MS, "The BME280 must be read more often than the camera");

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

// One connection is kept open between posts, so the TLS handshake (about a second) happens only when the server
// or the network has closed it. Its buffers stay in SRAM instead of being allocated and freed on every post.
HTTPClient g_http;
WiFiClient g_plain_client;
WiFiClientSecure g_tls_client;
bool g_tls_configured = false;
uint32_t g_connections = 0;  // Connections opened since start-up.

std::string trim_trailing_slash(std::string url) {
    while (!url.empty() && url.back() == '/') url.pop_back();
    return url;
}

bool is_https() { return g_base_url.rfind("https://", 0) == 0; }

// Closes the open connection, if any. Call when the URL or the network changes.
void close_connection() {
    g_plain_client.stop();
    g_tls_client.stop();
}

WiFiClient &publish_client() {
    if (!is_https()) return g_plain_client;
    if (!g_tls_configured) {
        g_tls_client.setInsecure();
        g_tls_configured = true;
    }
    return g_tls_client;
}

bool intervals_valid(uint32_t sensor_ms, uint32_t camera_ms) {
    return sensor_ms >= MIN_PUBLISH_INTERVAL_MS && sensor_ms < camera_ms;
}

__attribute__((format(printf, 2, 3))) void appendf(std::string &out, const char *fmt, ...) {
    char buf[256];
    va_list args;
    va_start(args, fmt);
    const int n = vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (n > 0) out.append(buf, static_cast<size_t>(n < static_cast<int>(sizeof(buf)) ? n : sizeof(buf) - 1));
}

// Posts to <base><path> on the open connection, opening one if needed. A connection that was already open may
// have been closed by the server since the last post, so a send failure on it is retried once on a new one. A
// read timeout is not retried: the server may already have the data, and it would add another HTTP_TIMEOUT_MS.
int post(const char *path, const char *content_type, const uint8_t *data, size_t len) {
    const std::string url = g_base_url + path;
    WiFiClient &client = publish_client();
    int code = -1;
    for (int attempt = 0; attempt < 2; ++attempt) {
        feed_watchdog();
        const bool reused = client.connected();
        g_http.setReuse(true);
        if (!g_http.begin(client, url.c_str())) return -1;
        g_http.setTimeout(HTTP_TIMEOUT_MS);
        g_http.addHeader("Content-Type", content_type);
        g_http.addHeader("X-Publisher-Id", g_pub_id.c_str());
        g_http.addHeader("X-Publisher-Key", g_pub_key.c_str());
        g_http.addHeader("ngrok-skip-browser-warning", "true");
        code = g_http.POST(const_cast<uint8_t *>(data), len);
        g_http.end();  // Keeps the connection open unless the server asked to close it.
        feed_watchdog();
        if (code > 0) {
            if (!reused) ++g_connections;
            return code;
        }
        client.stop();
        if (!reused || code == HTTPC_ERROR_READ_TIMEOUT) break;
    }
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
    const bool with_kpts = model_has_keypoints();
    size_t face_count = 0;
    if (with_kpts) {
        for (const auto &b : res.boxes) {
            if (b.has_face) ++face_count;
        }
    }

    std::string out;
    out.reserve(2048 + res.boxes.size() * 48 + face_count * 128 + res.tiles.size() * 32);

    const std::string ip = WiFi.status() == WL_CONNECTED ? WiFi.localIP().toString().c_str() : "";
    appendf(out,
            "{\"ok\":true,\"type\":\"camera\",\"publisher_id\":\"%s\",\"frame_seq\":%lu,\"uptime_ms\":%lu,"
            "\"wifi_rssi_dbm\":%d,\"ip\":\"%s\","
            "\"image\":{\"width\":%d,\"height\":%d,\"format\":\"JPEG\",\"bytes\":%u,\"quality\":%d},"
            "\"head_count\":%u,",
            g_pub_id.c_str(), static_cast<unsigned long>(frame_seq), static_cast<unsigned long>(millis()),
            WiFi.status() == WL_CONNECTED ? WiFi.RSSI() : 0, ip.c_str(), res.width, res.height,
            static_cast<unsigned>(jpeg_len), camera_jpeg_quality(), static_cast<unsigned>(res.boxes.size()));
    if (with_kpts) {
        appendf(out, "\"face_count\":%u,", static_cast<unsigned>(face_count));
    }

    out.append("\"boxes\":[");
    for (size_t i = 0; i < res.boxes.size(); ++i) {
        const auto &b = res.boxes[i];
        appendf(out, "%s[%.1f,%.1f,%.1f,%.1f,%.4f]", i ? "," : "", b.x1, b.y1, b.x2, b.y2, b.score);
    }
    if (with_kpts) {
        out.append("],\"faces\":[");
        bool first_face = true;
        for (size_t i = 0; i < res.boxes.size(); ++i) {
            const auto &b = res.boxes[i];
            if (!b.has_face) continue;
            appendf(out, "%s{\"box_index\":%u,\"keypoints\":[", first_face ? "" : ",", static_cast<unsigned>(i));
            first_face = false;
            for (int k = 0; k < FACE_KPTS; ++k) {
                appendf(out, "%s[%.1f,%.1f,%.3f]", k ? "," : "", b.kpts[k].x, b.kpts[k].y, b.kpts[k].vis);
            }
            out.append("]}");
        }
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
        close_connection();  // The open connection may be to the old server.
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
        if (ms > 0 && intervals_valid(static_cast<uint32_t>(ms), g_camera_interval_ms)) {
            g_sensor_interval_ms = static_cast<uint32_t>(ms);
            save_publisher_prefs();
            Serial.printf("[CFG] Saved SENSOR_INTERVAL=%lu ms\n", static_cast<unsigned long>(g_sensor_interval_ms));
        } else {
            Serial.printf("[CFG] SENSOR_INTERVAL must be at least %lu ms and less than CAMERA_INTERVAL (%lu ms)\n",
                          static_cast<unsigned long>(MIN_PUBLISH_INTERVAL_MS),
                          static_cast<unsigned long>(g_camera_interval_ms));
        }
    } else if (line.rfind("CAMERA_INTERVAL ", 0) == 0) {
        const long ms = strtol(line.substr(16).c_str(), nullptr, 10);
        if (ms > 0 && intervals_valid(g_sensor_interval_ms, static_cast<uint32_t>(ms))) {
            g_camera_interval_ms = static_cast<uint32_t>(ms);
            save_publisher_prefs();
            Serial.printf("[CFG] Saved CAMERA_INTERVAL=%lu ms\n", static_cast<unsigned long>(g_camera_interval_ms));
        } else {
            Serial.printf("[CFG] CAMERA_INTERVAL must be more than SENSOR_INTERVAL (%lu ms)\n",
                          static_cast<unsigned long>(g_sensor_interval_ms));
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
    close_connection();  // A connection from before the network dropped cannot be used again.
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
    if (!intervals_valid(g_sensor_interval_ms, g_camera_interval_ms)) {
        Serial.printf("[CFG] Saved intervals %lu/%lu ms would not read the BME280 more often than the camera; using %d/%d ms\n",
                      static_cast<unsigned long>(g_sensor_interval_ms), static_cast<unsigned long>(g_camera_interval_ms),
                      SENSOR_INTERVAL_MS, CAMERA_INTERVAL_MS);
        g_sensor_interval_ms = SENSOR_INTERVAL_MS;
        g_camera_interval_ms = CAMERA_INTERVAL_MS;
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
uint32_t publish_connections() { return g_connections; }

// Publishes the latest BME280 sensor JSON to <base>/Sensor.
SensorPublishResult publish_sensor_json(const Bme280Reading &sensor, uint32_t sensor_seq, float bme_ms) {
    SensorPublishResult out;
    if (g_base_url.empty() || !ensure_wifi_connected()) return out;
    out.attempted = true;

    const std::string json = build_sensor_json(sensor, sensor_seq, bme_ms);
    int64_t t = esp_timer_get_time();
    out.http_code = post("/Sensor", "application/json", reinterpret_cast<const uint8_t *>(json.data()), json.size());
    out.upload_ms = lap_ms(t);
    out.ok = out.http_code >= 200 && out.http_code < 300;
    return out;
}

// Publishes the latest SXGA JPEG to <base>/Image and camera/detection JSON to <base>/Camera.
CameraPublishResult publish_camera_and_json(const FrameResult &res, uint32_t frame_seq, const uint8_t *jpg,
                                            size_t jpg_len) {
    CameraPublishResult out;
    if (g_base_url.empty() || !ensure_wifi_connected()) return out;
    out.attempted = true;

    int64_t t = esp_timer_get_time();
    out.image_http = post("/Image", "image/jpeg", jpg, jpg_len);
    out.image_ms = lap_ms(t);
    out.image_ok = out.image_http >= 200 && out.image_http < 300;

    const std::string json = build_camera_json(res, frame_seq, jpg_len, out.image_ms);
    t = esp_timer_get_time();
    out.json_http = post("/Camera", "application/json", reinterpret_cast<const uint8_t *>(json.data()), json.size());
    out.json_ms = lap_ms(t);
    out.json_ok = out.json_http >= 200 && out.json_http < 300;
    return out;
}

}  // namespace headcount
