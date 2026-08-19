#include "camera_driver.h"

#include "esp_log.h"

static const char *TAG = "camera_driver";

// XIAO ESP32S3 Sense camera pin map (§3.1). If you land on Alternative A
// (ESP32-S3-EYE) or Alternative B (generic ESP32-S3-CAM), this is the one
// block that changes -- everything else in this component is board-agnostic.
#define CAM_PIN_PWDN -1
#define CAM_PIN_RESET -1
#define CAM_PIN_XCLK 10
#define CAM_PIN_SIOD 40
#define CAM_PIN_SIOC 39
#define CAM_PIN_D7 48
#define CAM_PIN_D6 11
#define CAM_PIN_D5 12
#define CAM_PIN_D4 14
#define CAM_PIN_D3 16
#define CAM_PIN_D2 18
#define CAM_PIN_D1 17
#define CAM_PIN_D0 15
#define CAM_PIN_VSYNC 38
#define CAM_PIN_HREF 47
#define CAM_PIN_PCLK 13

static camera_config_t s_camera_config = {
    .pin_pwdn = CAM_PIN_PWDN,
    .pin_reset = CAM_PIN_RESET,
    .pin_xclk = CAM_PIN_XCLK,
    .pin_sccb_sda = CAM_PIN_SIOD,
    .pin_sccb_scl = CAM_PIN_SIOC,
    .pin_d7 = CAM_PIN_D7,
    .pin_d6 = CAM_PIN_D6,
    .pin_d5 = CAM_PIN_D5,
    .pin_d4 = CAM_PIN_D4,
    .pin_d3 = CAM_PIN_D3,
    .pin_d2 = CAM_PIN_D2,
    .pin_d1 = CAM_PIN_D1,
    .pin_d0 = CAM_PIN_D0,
    .pin_vsync = CAM_PIN_VSYNC,
    .pin_href = CAM_PIN_HREF,
    .pin_pclk = CAM_PIN_PCLK,
    .xclk_freq_hz = 20000000,
    .ledc_timer = LEDC_TIMER_0,
    .ledc_channel = LEDC_CHANNEL_0,
    // RGB888, not JPEG -- see header comment. Full sensor res (1600x1200);
    // preprocess.c crops/resizes down to the model input size, keeping the
    // "what field of view is this actually looking at" decision in one
    // place rather than baked into a small in-sensor frame size.
    .pixel_format = PIXFORMAT_RGB888,
    .frame_size = FRAMESIZE_UXGA,
    .jpeg_quality = 12,  // unused for RGB888, kept at driver default
    .fb_count = 2,       // double-buffered so capture task isn't blocked on inference returning a buffer
    .fb_location = CAMERA_FB_IN_PSRAM,
    .grab_mode = CAMERA_GRAB_WHEN_EMPTY,
};

esp_err_t camera_driver_init(void) {
    esp_err_t err = esp_camera_init(&s_camera_config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed: %s", esp_err_to_name(err));
        return err;
    }
    ESP_LOGI(TAG, "camera initialized (RGB888, UXGA sensor res, %d frame buffers in PSRAM)",
             s_camera_config.fb_count);
    return ESP_OK;
}

esp_err_t camera_driver_capture(camera_fb_t **out_fb) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
        ESP_LOGE(TAG, "esp_camera_fb_get returned NULL");
        return ESP_FAIL;
    }
    *out_fb = fb;
    return ESP_OK;
}

void camera_driver_return(camera_fb_t *fb) {
    if (fb) {
        esp_camera_fb_return(fb);
    }
}

esp_err_t camera_driver_power_down(void) {
    // §7.5 stretch goal. XIAO Sense ties PWDN low on-board (CAM_PIN_PWDN
    // == -1 above means "not GPIO controlled"), so a real power-down here
    // needs either a board rework or falling back to esp_camera_deinit()
    // between triggers and re-init on wake -- measure whether that
    // round-trip cost is worth it (§7.5) before wiring this up for real.
    ESP_LOGW(TAG, "camera_driver_power_down: not implemented for this board's PWDN wiring");
    return ESP_ERR_NOT_SUPPORTED;
}

esp_err_t camera_driver_power_up(void) {
    ESP_LOGW(TAG, "camera_driver_power_up: not implemented for this board's PWDN wiring");
    return ESP_ERR_NOT_SUPPORTED;
}
