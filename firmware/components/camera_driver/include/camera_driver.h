// OV2640 init & frame capture (plan §7.2). Thin wrapper around the
// espressif/esp32-camera managed component -- kept as its own component so
// the capture task (main/app_main.c) doesn't need to know pin maps or
// sensor config, and so the board-specific bits below are the only thing
// you touch when/if you switch off the XIAO ESP32S3 Sense (§3.1, Alt A/B).

#pragma once

#include "esp_camera.h"
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// Initializes the OV2640 over the XIAO ESP32S3 Sense's camera pin map.
// Frame format is fixed to RGB888 here (not JPEG) so downstream
// preprocessing never has to decode -- trades a bit of DMA bandwidth for a
// much simpler, more deterministic preprocess stage (§9.1 golden reference
// needs a fixed, simple pixel format to replicate bit-for-bit).
esp_err_t camera_driver_init(void);

// Blocking capture of one frame. Returns a camera_fb_t* owned by the
// esp32-camera driver -- caller MUST call camera_driver_return() when done
// with it, or the driver's frame buffer pool starves.
esp_err_t camera_driver_capture(camera_fb_t **out_fb);

// Returns a frame buffer obtained from camera_driver_capture() back to the
// driver's pool.
void camera_driver_return(camera_fb_t *fb);

// Power-down / power-up hooks for the §7.5 power-management stretch goal
// (camera power-down between triggers). No-ops until you wire them to the
// actual PWDN pin behavior for your board.
esp_err_t camera_driver_power_down(void);
esp_err_t camera_driver_power_up(void);

#ifdef __cplusplus
}
#endif
