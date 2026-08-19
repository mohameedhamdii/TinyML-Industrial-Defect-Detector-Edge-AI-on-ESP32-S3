#include "telemetry.h"

#include "esp_log.h"
#include "sdkconfig.h"

static const char *TAG = "telemetry";

#ifdef CONFIG_ENABLE_TELEMETRY

#include "esp_event.h"
#include "esp_wifi.h"
#include "nvs_flash.h"

esp_err_t telemetry_init(void) {
    // Minimal WiFi station bring-up. Fill in CONFIG_TELEMETRY_WIFI_SSID /
    // CONFIG_TELEMETRY_WIFI_PASSWORD via `idf.py menuconfig` (add a
    // Kconfig.projbuild entry for these two strings if you implement this
    // for real) and point the actual report transport (HTTP POST, MQTT
    // publish, whatever fits) at your endpoint of choice below.
    ESP_LOGW(TAG, "telemetry enabled but transport not implemented -- this is a stub, see plan §13");
    return ESP_OK;
}

void telemetry_report(unsigned cycle_id, const char *label, float confidence) {
    ESP_LOGI(TAG, "telemetry (stub): cycle=%u label=%s confidence=%.2f -- not actually sent anywhere yet", cycle_id,
              label, confidence);
}

#else  // !CONFIG_ENABLE_TELEMETRY

esp_err_t telemetry_init(void) {
    return ESP_OK;  // intentional no-op -- telemetry disabled, standalone/offline mode (§2)
}

void telemetry_report(unsigned cycle_id, const char *label, float confidence) {
    (void)cycle_id;
    (void)label;
    (void)confidence;
    // intentional no-op
}

#endif  // CONFIG_ENABLE_TELEMETRY
