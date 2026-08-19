#include "postprocess.h"

classification_result_t postprocess_classify(const int8_t *output, int num_classes, float out_scale,
                                              int out_zero_point) {
    int best_idx = 0;
    float best_prob = -1.0f;
    for (int i = 0; i < num_classes; i++) {
        float prob = (output[i] - out_zero_point) * out_scale;
        if (prob > best_prob) {
            best_prob = prob;
            best_idx = i;
        }
    }
    classification_result_t result = {.predicted_idx = best_idx, .confidence = best_prob};
    return result;
}

void postprocess_debounce_init(debounce_state_t *state, int required_consecutive, float confidence_threshold) {
    state->consecutive_defective_count = 0;
    state->required_consecutive = required_consecutive;
    state->confidence_threshold = confidence_threshold;
}

void postprocess_debounce_reset(debounce_state_t *state) {
    state->consecutive_defective_count = 0;
}

bool postprocess_debounce_update(debounce_state_t *state, const classification_result_t *result,
                                  int defective_label_idx) {
    bool qualifying_defective =
        (result->predicted_idx == defective_label_idx) && (result->confidence >= state->confidence_threshold);

    if (qualifying_defective) {
        state->consecutive_defective_count++;
    } else {
        // Any non-qualifying frame resets the streak -- deliberately
        // strict (a single "OK" or low-confidence frame in the middle of
        // a run of "defective" frames restarts the count) rather than a
        // sliding-window majority vote, to bias toward false-rejects over
        // false-accepts per the asymmetric cost noted in §1.2/§9.3.
        state->consecutive_defective_count = 0;
    }

    return state->consecutive_defective_count >= state->required_consecutive;
}
