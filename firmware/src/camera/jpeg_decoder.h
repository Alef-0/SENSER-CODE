#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "esp_heap_caps.h"
#include "esp_jpeg_dec.h"

namespace headcount {

namespace {

uint16_t *g_rgb565_buf = nullptr;
size_t g_rgb565_cap = 0;  // Bytes; stays 0 until the buffer exists, so decoding fails safely.

// A JPEG opened for decoding; closed automatically.
struct JpegReader {
    jpeg_dec_handle_t dec = nullptr;
    jpeg_dec_io_t io = {};
    jpeg_dec_header_info_t info = {};
    int out_len = 0;

    JpegReader() = default;
    JpegReader(const JpegReader &) = delete;
    JpegReader &operator=(const JpegReader &) = delete;
    ~JpegReader() {
        if (dec) jpeg_dec_close(dec);
    }

    // Reads the header. Decoding will shrink the image to `scale`, or keep its size if `scale` is {0, 0}.
    bool open(const uint8_t *jpg, size_t jpg_len, jpeg_resolution_t scale) {
        jpeg_dec_config_t cfg = DEFAULT_JPEG_DEC_CONFIG();
        cfg.output_type = JPEG_PIXEL_FORMAT_RGB565_LE;
        cfg.scale = scale;
        if (jpeg_dec_open(&cfg, &dec) != JPEG_ERR_OK || !dec) return false;
        io.inbuf = const_cast<uint8_t *>(jpg);
        io.inbuf_len = static_cast<int>(jpg_len);
        io.outbuf = reinterpret_cast<uint8_t *>(g_rgb565_buf);
        return jpeg_dec_parse_header(dec, &io, &info) == JPEG_ERR_OK &&
               jpeg_dec_get_outbuf_len(dec, &out_len) == JPEG_ERR_OK && out_len > 0;
    }

    bool fits() const { return static_cast<size_t>(out_len) <= g_rgb565_cap; }
    bool decode() { return fits() && jpeg_dec_process(dec, &io) == JPEG_ERR_OK; }
};

// The largest size with about the same shape that fits the buffer. The decoder needs multiples of 8.
jpeg_resolution_t fit_to_buffer(int w, int h) {
    const float max_pixels = static_cast<float>(g_rgb565_cap / sizeof(uint16_t));
    const float scale = sqrtf(max_pixels / (static_cast<float>(w) * h));
    jpeg_resolution_t size = {};
    size.width = static_cast<uint16_t>(static_cast<int>(w * scale) & ~7);
    size.height = static_cast<uint16_t>(static_cast<int>(h * scale) & ~7);
    return size;
}

}  // namespace

// Allocates the decoded-frame buffer in PSRAM.
bool init_jpeg_decoder(int max_w, int max_h) {
    const size_t bytes = static_cast<size_t>(max_w) * max_h * sizeof(uint16_t);
    g_rgb565_buf = static_cast<uint16_t *>(heap_caps_aligned_alloc(16, bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!g_rgb565_buf) return false;
    g_rgb565_cap = bytes;
    return true;
}

void free_jpeg_decoder() {
    heap_caps_free(g_rgb565_buf);
    g_rgb565_buf = nullptr;
    g_rgb565_cap = 0;
}

// Decodes into the buffer returned by rgb565_frame(). A JPEG too large for the buffer is shrunk while it is
// decoded, so out_w x out_h can be smaller than jpg_w x jpg_h. Sets the sizes only on success.
bool decode_jpeg_to_rgb565(const uint8_t *jpg, size_t jpg_len, int &out_w, int &out_h, int &jpg_w, int &jpg_h) {
    JpegReader full;
    if (!g_rgb565_buf || !full.open(jpg, jpg_len, {})) return false;
    const int w = full.info.width, h = full.info.height;
    if (w <= 0 || h <= 0) return false;
    if (full.fits()) {
        if (!full.decode()) return false;
        out_w = w;
        out_h = h;
    } else {
        const jpeg_resolution_t size = fit_to_buffer(w, h);
        JpegReader shrunk;
        if (size.width == 0 || size.height == 0 || !shrunk.open(jpg, jpg_len, size) || !shrunk.decode()) return false;
        out_w = size.width;
        out_h = size.height;
    }
    jpg_w = w;
    jpg_h = h;
    return true;
}

const uint16_t *rgb565_frame() { return g_rgb565_buf; }

}  // namespace headcount
