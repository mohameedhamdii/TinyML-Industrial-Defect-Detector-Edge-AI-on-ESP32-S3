// Crop/resize/normalize/quantize into the model input tensor (plan §7.2).
//
// This is the ON-DEVICE HALF of the golden-reference pair in §9.1 --
// testing/preprocessing_golden_reference.py must replicate this file's
// crop box, resize algorithm (nearest-neighbor), and quantization rounding
// bit-for-bit. If you change any constant or algorithm here, mirror the
// change there or the equivalence check will "fail" on a difference that
// isn't actually a bug.

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "camera_driver.h"
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// Fixed field-of-view crop, in source-frame pixel coordinates. The rig is
// stationary (§8) so this is a constant tuned once during Phase 3/4 bring
// up, not detected per-frame. Update these four values (and the matching
// --crop args to the Python golden reference) if the camera mount moves.
typedef struct {
    int x0, y0, x1, y1;
} crop_box_t;

extern const crop_box_t kDefaultCropBox;

// Model input tensor quantization parameters -- read these from the
// converted .tflite's input_details (ml/quantize.py prints them), do NOT
// guess/hardcode without checking, they change if you retrain.
typedef struct {
    int image_size;      // e.g. 96 for 96x96x3
    float input_scale;
    int input_zero_point;
} preprocess_quant_params_t;

// Runs crop -> resize -> normalize -> quantize on one captured frame.
// out_tensor must be at least (image_size * image_size * 3) bytes.
// Returns ESP_OK, or ESP_ERR_INVALID_SIZE if out_tensor_len is too small.
esp_err_t preprocess_run(const camera_fb_t *fb, const crop_box_t *crop,
                          const preprocess_quant_params_t *quant, int8_t *out_tensor,
                          size_t out_tensor_len);

#ifdef __cplusplus
}
#endif
