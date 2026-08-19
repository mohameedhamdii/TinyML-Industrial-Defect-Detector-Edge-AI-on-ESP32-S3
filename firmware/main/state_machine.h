// State machine (plan §7.4):
//   IDLE -> PART_DETECTED -> CAPTURING -> PREPROCESSING -> INFERRING
//        -> DECIDING -> ACTUATING -> LOGGING -> IDLE
//
// The states exist as a documentation/instrumentation aid as much as a
// literal switch statement -- the real concurrency is the 3-task/queue
// split in §7.3 (capture task, inference task, actuation/telemetry task).
// This header also owns the LAT log macro used for §9.4 latency
// benchmarking; testing/latency_report.py parses its exact output format,
// so don't change the format string without updating that parser too.

#pragma once

#include <stdint.h>
#include "esp_timer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    STATE_IDLE = 0,
    STATE_PART_DETECTED,
    STATE_CAPTURING,
    STATE_PREPROCESSING,
    STATE_INFERRING,
    STATE_DECIDING,
    STATE_ACTUATING,
    STATE_LOGGING,
    STATE_COUNT,
} pipeline_state_t;

extern const char *const kStateNames[STATE_COUNT];

// One "cycle" = one part's trip through the whole pipeline. Used to
// correlate LAT log lines across stages for a given part (see
// testing/latency_report.py note about true per-cycle end-to-end latency
// vs. summed per-stage p95s).
typedef struct {
    uint32_t cycle_id;
    int64_t stage_start_us;
} latency_tracker_t;

static inline void latency_tracker_begin(latency_tracker_t *t) {
    t->stage_start_us = esp_timer_get_time();
}

// Prints "LAT,<cycle_id>,<stage_name>,<duration_us>" -- format is a
// contract with testing/latency_report.py's _LINE_RE regex.
#ifdef LATENCY_LOG
#include <stdio.h>
#define LATENCY_STAGE_END(tracker, stage_name)                                    \
    do {                                                                          \
        int64_t _dur = esp_timer_get_time() - (tracker)->stage_start_us;          \
        printf("LAT,%u,%s,%lld\n", (unsigned)(tracker)->cycle_id, (stage_name),   \
               (long long)_dur);                                                  \
    } while (0)
#else
#define LATENCY_STAGE_END(tracker, stage_name) ((void)0)
#endif

// Result of one inference cycle, passed inference_task -> actuation_task
// over a queue (§7.3).
typedef struct {
    uint32_t cycle_id;
    int predicted_label_idx;   // index into kLabels (firmware/model/labels.h)
    float confidence;          // post-softmax, dequantized
    bool debounced_defective;  // after §7.4/postprocess temporal debounce
} inference_result_t;

#ifdef __cplusplus
}
#endif
