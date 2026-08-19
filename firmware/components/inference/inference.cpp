// Interpreter setup, op resolver, tensor arena, run wrapper (plan §7.2,
// §6.3). Note on naming (plan §2): this uses the `tflite::` / `TfLite*`
// APIs from the `tensorflow/tflite-micro` repo, which Google rebranded
// "LiteRT for Microcontrollers" in 2024 -- same code, current name used in
// docs/README per the plan's explicit note.

#include "inference.h"

#include <cstdio>
#include <cstring>

#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "labels.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char *TAG = "inference";

namespace {

// PLACEHOLDER -- replace with the value testing/arena_sizing_harness.py
// measures for your actual trained model (§6.4). This default is
// deliberately generous so early bring-up (Phase 3) doesn't fail on arena
// size before the model even exists; it is NOT the number to report in
// §10.
#ifdef ARENA_PROBE_SIZE
constexpr int kTensorArenaSize = ARENA_PROBE_SIZE;
#else
constexpr int kTensorArenaSize = 96 * 1024;
#endif

alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];

const tflite::Model *g_model = nullptr;
tflite::MicroInterpreter *g_interpreter = nullptr;
TfLiteTensor *g_input = nullptr;
TfLiteTensor *g_output = nullptr;

// Op set for a depthwise-separable CNN with a global-average-pool + dense
// + softmax head (models/custom_cnn.py) or a MobileNetV2 head
// (models/mobilenet_transfer.py). Re-check against the actual converted
// .tflite's op list if you add architectures -- an unsupported op fails
// AllocateTensors() with a clear "didn't find op" log line, not a silent
// wrong answer, so this is a fast thing to fix if it happens.
tflite::MicroMutableOpResolver<12> g_resolver;

bool g_resolver_initialized = false;

void ensure_resolver() {
    if (g_resolver_initialized) return;
    g_resolver.AddConv2D();
    g_resolver.AddDepthwiseConv2D();
    g_resolver.AddFullyConnected();
    g_resolver.AddSoftmax();
    g_resolver.AddMean();        // GlobalAveragePooling2D lowers to MEAN
    g_resolver.AddPad();         // "same" padding on stride>=2 can lower to PAD + CONV
    g_resolver.AddQuantize();
    g_resolver.AddDequantize();
    g_resolver.AddReshape();
    g_resolver.AddRelu();
    g_resolver.AddRelu6();
    g_resolver.AddAdd();         // residual/skip paths, unused by default custom_cnn but harmless
    g_resolver_initialized = true;
}

}  // namespace

extern "C" esp_err_t inference_init(void) {
    g_model = tflite::GetModel(g_model_data);
    if (g_model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "model schema version %lu != supported %d", (unsigned long)g_model->version(),
                  TFLITE_SCHEMA_VERSION);
        return ESP_FAIL;
    }

    ensure_resolver();

    static tflite::MicroInterpreter static_interpreter(g_model, g_resolver, g_tensor_arena, kTensorArenaSize);
    g_interpreter = &static_interpreter;

    TfLiteStatus alloc_status = g_interpreter->AllocateTensors();

#ifdef INFERENCE_ARENA_PROBE
    // Contract with testing/arena_sizing_harness.py: print exactly one of
    // these two lines, then halt -- do not proceed to normal operation.
    printf(alloc_status == kTfLiteOk ? "ARENA_PROBE:OK\n" : "ARENA_PROBE:FAIL\n");
    fflush(stdout);
    while (true) {
        vTaskDelay(portMAX_DELAY);
    }
#endif

    if (alloc_status != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors() failed (arena=%d bytes) -- run "
                       "testing/arena_sizing_harness.py to find the minimal safe size",
                  kTensorArenaSize);
        return ESP_FAIL;
    }

    g_input = g_interpreter->input(0);
    g_output = g_interpreter->output(0);

    size_t used_bytes = g_interpreter->arena_used_bytes();
    ESP_LOGI(TAG, "interpreter ready: arena=%d bytes allocated, %u bytes actually used, model=%u bytes",
              kTensorArenaSize, (unsigned)used_bytes, (unsigned)g_model_data_len);

    if (kNumLabels != inference_get_num_classes()) {
        ESP_LOGW(TAG, "labels.h has %d labels but model output has %d classes -- "
                       "these were meant to be generated together by "
                       "ml/convert_to_c_array.py, check for a stale file",
                  kNumLabels, inference_get_num_classes());
    }

    return ESP_OK;
}

extern "C" esp_err_t inference_get_input_quant_params(float *out_scale, int *out_zero_point) {
    if (!g_input || !out_scale || !out_zero_point) return ESP_ERR_INVALID_STATE;
    *out_scale = g_input->params.scale;
    *out_zero_point = g_input->params.zero_point;
    return ESP_OK;
}

extern "C" esp_err_t inference_get_output_quant_params(float *out_scale, int *out_zero_point) {
    if (!g_output || !out_scale || !out_zero_point) return ESP_ERR_INVALID_STATE;
    *out_scale = g_output->params.scale;
    *out_zero_point = g_output->params.zero_point;
    return ESP_OK;
}

extern "C" int inference_get_input_size(void) {
    if (!g_input || g_input->dims->size < 2) return -1;
    return g_input->dims->data[1];  // NHWC, dims[1] == H == W (square input)
}

extern "C" int inference_get_num_classes(void) {
    if (!g_output || g_output->dims->size < 2) return -1;
    return g_output->dims->data[g_output->dims->size - 1];
}

extern "C" esp_err_t inference_run(const int8_t *input, size_t input_len, int8_t *output_out,
                                    size_t output_out_len) {
    if (!g_interpreter || !g_input || !g_output) return ESP_ERR_INVALID_STATE;
    if (input_len != g_input->bytes) {
        ESP_LOGE(TAG, "input_len %u != model expects %u", (unsigned)input_len, (unsigned)g_input->bytes);
        return ESP_ERR_INVALID_SIZE;
    }
    if (output_out_len < g_output->bytes) {
        ESP_LOGE(TAG, "output_out_len %u < model produces %u", (unsigned)output_out_len, (unsigned)g_output->bytes);
        return ESP_ERR_INVALID_SIZE;
    }

    memcpy(g_input->data.int8, input, input_len);

    if (g_interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke() failed");
        return ESP_FAIL;
    }

    memcpy(output_out, g_output->data.int8, g_output->bytes);
    return ESP_OK;
}
