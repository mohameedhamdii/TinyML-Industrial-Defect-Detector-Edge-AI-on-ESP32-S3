// Interpreter setup, op resolver, tensor arena, run wrapper (plan §7.2).
// Implemented in inference.cpp because LiteRT Micro's C++ API requires it;
// this header exposes a plain-C surface so main/app_main.c (and the rest
// of the firmware, which is C) doesn't need to touch C++ at all.

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// Builds the interpreter against firmware/model/model_data.h and allocates
// the tensor arena. Arena size is set at compile time (see inference.cpp,
// kTensorArenaSize) -- update it with the value
// testing/arena_sizing_harness.py measures for your actual trained model;
// the default here is a conservative placeholder, not a measured number
// (§6.4 is explicit that this must not be guessed for the number you
// actually report).
esp_err_t inference_init(void);

// Model input tensor quantization params, read back from the loaded model
// so preprocess.c's caller can pass the SAME scale/zero-point actually
// baked into the .tflite rather than a hand-copied constant that can go
// stale after a retrain.
esp_err_t inference_get_input_quant_params(float *out_scale, int *out_zero_point);
esp_err_t inference_get_output_quant_params(float *out_scale, int *out_zero_point);
int inference_get_input_size(void);   // e.g. 96 for a 96x96x3 model
int inference_get_num_classes(void);

// Runs one forward pass. input must be exactly
// (input_size * input_size * 3) int8 bytes, already preprocessed
// (preprocess.c's output feeds directly here). output_out must have room
// for inference_get_num_classes() int8 values.
esp_err_t inference_run(const int8_t *input, size_t input_len, int8_t *output_out, size_t output_out_len);

#ifdef __cplusplus
}
#endif
