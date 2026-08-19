// Entry point + task/queue wiring (plan §7.3: capture task, inference
// task, actuation/telemetry task, connected by queues rather than one
// monolithic loop -- so a slow inference doesn't stall the trigger ISR's
// debounce window, and actuation timing isn't at the mercy of camera DMA
// jitter).
//
//   trigger ISR --sem--> [capture task] --frame_queue--> [inference task]
//                                                              |
//                                                     result_queue
//                                                              v
//                                                     [actuation task]
//
// State machine states (state_machine.h) are logged at each transition for
// visibility but the actual concurrency boundary is the task split above,
// not a single switch statement -- see plan §7.4 vs §7.3.

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "actuation.h"
#include "camera_driver.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "inference.h"
#include "labels.h"
#include "nvs_flash.h"
#include "postprocess.h"
#include "preprocess.h"
#include "state_machine.h"
#include "telemetry.h"
#include "trigger.h"

static const char *TAG = "app_main";

// Tune to taste (plan §7.4): number of qualifying "defective" frames in a
// row required before actuation fires. 1 = react to the very first frame
// (fastest, most flicker-prone); 3 = requires sustained agreement (slower
// worst-case latency, much more robust to a single bad frame -- see the
// asymmetric false-accept/false-reject cost discussion in §1.2/§9.3).
#define DEBOUNCE_REQUIRED_CONSECUTIVE 2
#define DEBOUNCE_CONFIDENCE_THRESHOLD 0.70f

// Per plan §7.4, one "cycle" = camera keeps sampling frames for a single
// part until either debounce fires (-> DEFECTIVE) or a cap is hit
// (-> OK by default, part assumed to have passed through). This bounds
// worst-case per-part latency instead of sampling forever if a part is
// borderline.
#define MAX_FRAMES_PER_PART 8

typedef struct {
    camera_fb_t *fb;
    uint32_t cycle_id;
} frame_msg_t;

static QueueHandle_t s_frame_queue;
static QueueHandle_t s_result_queue;

static crop_box_t s_crop_box;
static preprocess_quant_params_t s_quant_params;
static int s_defective_label_idx = -1;

static void capture_task(void *arg) {
    uint32_t cycle_id = 0;
    while (true) {
        ESP_LOGI(TAG, "[%s] waiting for part...", kStateNames[STATE_IDLE]);
        if (!trigger_wait_for_part(portMAX_DELAY)) {
            continue;  // timeout case unused with portMAX_DELAY, kept for future non-blocking use
        }
        cycle_id++;
        ESP_LOGI(TAG, "[%s] cycle %u", kStateNames[STATE_PART_DETECTED], (unsigned)cycle_id);

        // Sample up to MAX_FRAMES_PER_PART frames for this one part,
        // feeding each into the inference pipeline until the actuation
        // task's debounce logic decides the part's fate (see comment at
        // top of file). We don't wait for that decision here -- the
        // capture task just keeps the frame pump going up to the cap.
        for (int i = 0; i < MAX_FRAMES_PER_PART; i++) {
            latency_tracker_t t;
            latency_tracker_begin(&t);

            camera_fb_t *fb = NULL;
            if (camera_driver_capture(&fb) != ESP_OK) {
                ESP_LOGE(TAG, "capture failed, skipping frame");
                continue;
            }
            LATENCY_STAGE_END(&t, "capture");

            frame_msg_t msg = {.fb = fb, .cycle_id = cycle_id};
            if (xQueueSend(s_frame_queue, &msg, pdMS_TO_TICKS(100)) != pdTRUE) {
                ESP_LOGW(TAG, "frame_queue full, dropping frame (inference task falling behind)");
                camera_driver_return(fb);
            }
        }
    }
}

static void inference_task(void *arg) {
    const int input_size = inference_get_input_size();
    const int num_classes = inference_get_num_classes();
    int8_t *input_tensor = (int8_t *)malloc(input_size * input_size * 3);
    int8_t *output_tensor = (int8_t *)malloc(num_classes);

    frame_msg_t msg;
    while (true) {
        if (xQueueReceive(s_frame_queue, &msg, portMAX_DELAY) != pdTRUE) continue;

        latency_tracker_t t;
        latency_tracker_begin(&t);
        esp_err_t err = preprocess_run(msg.fb, &s_crop_box, &s_quant_params, input_tensor,
                                        input_size * input_size * 3);
        LATENCY_STAGE_END(&t, "preprocess");
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "preprocess failed: %s", esp_err_to_name(err));
            camera_driver_return(msg.fb);
            continue;
        }

        latency_tracker_begin(&t);
        err = inference_run(input_tensor, input_size * input_size * 3, output_tensor, num_classes);
        LATENCY_STAGE_END(&t, "inference");
        camera_driver_return(msg.fb);  // frame buffer's job is done once the tensor is extracted
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "inference failed: %s", esp_err_to_name(err));
            continue;
        }

        latency_tracker_begin(&t);
        float out_scale;
        int out_zero_point;
        inference_get_output_quant_params(&out_scale, &out_zero_point);
        classification_result_t cls = postprocess_classify(output_tensor, num_classes, out_scale, out_zero_point);
        LATENCY_STAGE_END(&t, "decision");

        inference_result_t result = {
            .cycle_id = msg.cycle_id,
            .predicted_label_idx = cls.predicted_idx,
            .confidence = cls.confidence,
            .debounced_defective = false,  // decided by actuation_task, which owns debounce state
        };
        if (xQueueSend(s_result_queue, &result, pdMS_TO_TICKS(100)) != pdTRUE) {
            ESP_LOGW(TAG, "result_queue full, dropping result");
        }
    }
}

static void actuation_task(void *arg) {
    debounce_state_t debounce;
    postprocess_debounce_init(&debounce, DEBOUNCE_REQUIRED_CONSECUTIVE, DEBOUNCE_CONFIDENCE_THRESHOLD);
    uint32_t current_cycle = 0;

    inference_result_t result;
    while (true) {
        if (xQueueReceive(s_result_queue, &result, portMAX_DELAY) != pdTRUE) continue;

        if (result.cycle_id != current_cycle) {
            // New part -- old debounce state must not leak across parts.
            postprocess_debounce_reset(&debounce);
            current_cycle = result.cycle_id;
        }

        classification_result_t cls = {.predicted_idx = result.predicted_label_idx, .confidence = result.confidence};
        bool fires = postprocess_debounce_update(&debounce, &cls, s_defective_label_idx);

        ESP_LOGI(TAG, "[%s] cycle=%u label_idx=%d confidence=%.2f debounce_fires=%d", kStateNames[STATE_DECIDING],
                  (unsigned)result.cycle_id, result.predicted_label_idx, result.confidence, fires);

        if (fires) {
            ESP_LOGW(TAG, "[%s] cycle %u -> DEFECTIVE", kStateNames[STATE_ACTUATING], (unsigned)result.cycle_id);
            actuation_signal_defective();
        } else {
            actuation_signal_ok();
        }

        telemetry_report(result.cycle_id, result.predicted_label_idx == s_defective_label_idx ? "defective" : "ok",
                          result.confidence);
    }
}

void app_main(void) {
    ESP_LOGI(TAG, "TinyML Defect Detector starting");

    ESP_ERROR_CHECK(nvs_flash_init());
    ESP_ERROR_CHECK(camera_driver_init());
    ESP_ERROR_CHECK(actuation_init());
    ESP_ERROR_CHECK(trigger_init());
    ESP_ERROR_CHECK(inference_init());
    ESP_ERROR_CHECK(telemetry_init());

    s_crop_box = kDefaultCropBox;
    s_quant_params.image_size = inference_get_input_size();
    inference_get_input_quant_params(&s_quant_params.input_scale, &s_quant_params.input_zero_point);

    for (int i = 0; i < kNumLabels; i++) {
        if (strcmp(kLabels[i], "defective") == 0) {
            s_defective_label_idx = i;
        }
    }
    if (s_defective_label_idx < 0) {
        ESP_LOGE(TAG, "no 'defective' label found in labels.h -- check ml/convert_to_c_array.py --labels order");
    }

    s_frame_queue = xQueueCreate(4, sizeof(frame_msg_t));
    s_result_queue = xQueueCreate(4, sizeof(inference_result_t));

    actuation_idle();

    // Stack sizes are starting points, not measured (§6.4-style empirical
    // sizing applies to these too, in principle) -- watch
    // uxTaskGetStackHighWaterMark() during Phase 3/4 bring-up and tighten
    // or grow these if needed.
    xTaskCreate(capture_task, "capture_task", 4096, NULL, 5, NULL);
    xTaskCreate(inference_task, "inference_task", 8192, NULL, 5, NULL);
    xTaskCreate(actuation_task, "actuation_task", 4096, NULL, 5, NULL);
}
