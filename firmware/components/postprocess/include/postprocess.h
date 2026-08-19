// Dequantize + argmax, confidence threshold, temporal debounce (plan
// §7.2). Note: the training-side models (ml/models/custom_cnn.py,
// mobilenet_transfer.py) already have softmax as the final Keras layer,
// so the int8 model output IS a quantized probability distribution --
// "softmax" here means dequantizing it back to float, not re-computing it.

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int predicted_idx;
    float confidence;  // dequantized probability of predicted_idx, in [0, 1]
} classification_result_t;

// Dequantizes output (using the model's actual output scale/zero-point --
// get these from inference_get_output_quant_params(), don't hardcode) and
// returns the argmax class + its confidence.
classification_result_t postprocess_classify(const int8_t *output, int num_classes, float out_scale,
                                              int out_zero_point);

// Temporal debounce state: requires `required_consecutive` identical
// "defective" classifications above `confidence_threshold` before actually
// reporting a defect, to reject single-frame flicker (motion blur mid-
// transit, a stray reflection, etc.) rather than reacting to every frame
// individually. Call postprocess_debounce_reset() when a new part enters
// frame (PART_DETECTED -> CAPTURING transition) so debounce state from the
// previous part can't leak into this one.
typedef struct {
    int consecutive_defective_count;
    int required_consecutive;
    float confidence_threshold;
} debounce_state_t;

void postprocess_debounce_init(debounce_state_t *state, int required_consecutive, float confidence_threshold);
void postprocess_debounce_reset(debounce_state_t *state);

// Feeds one classification result into the debounce filter. Returns true
// only once `required_consecutive` qualifying defective frames have been
// seen in a row for this part.
bool postprocess_debounce_update(debounce_state_t *state, const classification_result_t *result,
                                  int defective_label_idx);

#ifdef __cplusplus
}
#endif
