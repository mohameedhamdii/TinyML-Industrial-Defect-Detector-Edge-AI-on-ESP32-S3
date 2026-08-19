#include "trigger.h"

#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/semphr.h"

static const char *TAG = "trigger";

// IR break-beam / reflective proximity sensor input (BOM §3.2). Active-low
// assumed here (beam broken / part reflected -> pin reads 0) -- flip
// GPIO_INTR_NEGEDGE to POSEDGE if your specific sensor module is
// active-high.
#define PIN_TRIGGER 4

// Debounce window: a second edge within this many microseconds of the
// first is treated as noise/bounce from the same physical part, not a new
// trigger. 30ms is generous for a mechanical/optical sensor; tighten it if
// the manual slider rig (§8) produces false double-triggers, loosen it if
// it's dropping legitimate closely-spaced parts.
#define DEBOUNCE_US 30000

static SemaphoreHandle_t s_trigger_sem = NULL;
static volatile int64_t s_last_isr_us = 0;

static void IRAM_ATTR trigger_isr_handler(void *arg) {
    int64_t now = esp_timer_get_time();
    if (now - s_last_isr_us < DEBOUNCE_US) {
        return;  // bounce -- ignore
    }
    s_last_isr_us = now;

    BaseType_t higher_priority_task_woken = pdFALSE;
    xSemaphoreGiveFromISR(s_trigger_sem, &higher_priority_task_woken);
    if (higher_priority_task_woken) {
        portYIELD_FROM_ISR();
    }
}

esp_err_t trigger_init(void) {
    s_trigger_sem = xSemaphoreCreateBinary();
    if (!s_trigger_sem) {
        return ESP_ERR_NO_MEM;
    }

    gpio_config_t cfg = {
        .pin_bit_mask = 1ULL << PIN_TRIGGER,
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_NEGEDGE,
    };
    gpio_config(&cfg);

    esp_err_t err = gpio_install_isr_service(0);
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {  // INVALID_STATE = already installed elsewhere, fine
        ESP_LOGE(TAG, "gpio_install_isr_service failed: %s", esp_err_to_name(err));
        return err;
    }

    err = gpio_isr_handler_add(PIN_TRIGGER, trigger_isr_handler, NULL);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "gpio_isr_handler_add failed: %s", esp_err_to_name(err));
        return err;
    }

    ESP_LOGI(TAG, "trigger initialized on GPIO%d (active-low, %dus debounce)", PIN_TRIGGER, DEBOUNCE_US);
    return ESP_OK;
}

bool trigger_wait_for_part(TickType_t timeout_ticks) {
    return xSemaphoreTake(s_trigger_sem, timeout_ticks) == pdTRUE;
}
