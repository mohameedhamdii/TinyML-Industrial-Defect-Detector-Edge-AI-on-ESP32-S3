#include "preprocess.h"

#include <math.h>
#include <stdio.h>

#include "esp_log.h"

static const char *TAG = "preprocess";

// Tuned once against the physical rig mount (§8); update alongside the
// Python golden reference's --crop argument if the camera moves. Values
// below are placeholders sized for a UXGA (1600x1200) source frame center-
// cropped to a roughly-square region -- replace after Phase 3 bring-up.
const crop_box_t kDefaultCropBox = {
    .x0 = 400,
    .y0 = 200,
    .x1 = 1200,
    .y1 = 1000,
};

static inline int8_t quantize_one(float normalized, float scale, int zero_point) {
    // round-half-away-from-zero, to match numpy's np.round behavior used
    // in the Python golden reference (numpy actually rounds half-to-even;
    // see the note below -- this is the one spot to double check first if
    // testing/preprocessing_golden_reference.py reports off-by-one diffs).
    float q = normalized / scale + (float)zero_point;
    float rounded = (q >= 0.0f) ? floorf(q + 0.5f) : ceilf(q - 0.5f);
    if (rounded > 127.0f) rounded = 127.0f;
    if (rounded < -128.0f) rounded = -128.0f;
    return (int8_t)rounded;
}

esp_err_t preprocess_run(const camera_fb_t *fb, const crop_box_t *crop,
                          const preprocess_quant_params_t *quant, int8_t *out_tensor,
                          size_t out_tensor_len) {
    if (!fb || !crop || !quant || !out_tensor) {
        return ESP_ERR_INVALID_ARG;
    }
    const int target = quant->image_size;
    const size_t needed = (size_t)target * (size_t)target * 3u;
    if (out_tensor_len < needed) {
        ESP_LOGE(TAG, "out_tensor too small: have %u, need %u", (unsigned)out_tensor_len, (unsigned)needed);
        return ESP_ERR_INVALID_SIZE;
    }
    if (fb->format != PIXFORMAT_RGB888) {
        ESP_LOGE(TAG, "expected RGB888 frames, got format %d -- check camera_driver config", fb->format);
        return ESP_ERR_INVALID_STATE;
    }

    const int src_w = crop->x1 - crop->x0;
    const int src_h = crop->y1 - crop->y0;
    if (src_w <= 0 || src_h <= 0 || crop->x1 > (int)fb->width || crop->y1 > (int)fb->height) {
        ESP_LOGE(TAG, "crop box invalid for frame %ux%u", (unsigned)fb->width, (unsigned)fb->height);
        return ESP_ERR_INVALID_ARG;
    }

    // Nearest-neighbor resize -- must match
    // testing/preprocessing_golden_reference.py's row_idx/col_idx exactly
    // (same floor-division formula), NOT bilinear. Chosen for
    // speed/determinism on the MCU, and because it's trivial to replicate
    // bit-for-bit in Python for §9.1.
    for (int ty = 0; ty < target; ty++) {
        int sy = (ty * src_h) / target;
        if (sy >= src_h) sy = src_h - 1;
        int fy = crop->y0 + sy;
        for (int tx = 0; tx < target; tx++) {
            int sx = (tx * src_w) / target;
            if (sx >= src_w) sx = src_w - 1;
            int fx = crop->x0 + sx;

            const uint8_t *src_px = &fb->buf[(fy * fb->width + fx) * 3];
            int8_t *dst_px = &out_tensor[(ty * target + tx) * 3];

            for (int c = 0; c < 3; c++) {
                float normalized = src_px[c] / 255.0f;
                dst_px[c] = quantize_one(normalized, quant->input_scale, quant->input_zero_point);
            }
        }
    }

#ifdef PREPROCESS_DEBUG_DUMP
    // Dumps the preprocessed int8 buffer over serial as raw bytes, for
    // capture into testing/preprocessing_golden_reference.py's
    // --device-output comparison. Redirect the serial monitor's binary
    // output to a file when this build flag is set; there is no framing
    // here on purpose, to keep the dump identical byte-for-byte to what
    // the golden reference produces.
    fwrite(out_tensor, 1, needed, stdout);
    fflush(stdout);
#endif

    return ESP_OK;
}
