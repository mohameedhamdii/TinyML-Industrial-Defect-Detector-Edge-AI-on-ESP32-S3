#include "actuation.h"

#include "driver/gpio.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static const char *TAG = "actuation";

// Adjust to your actual wiring (BOM §3.2). Set any pin to
// ACTUATION_PIN_UNUSED if you didn't populate that part of the BOM (buzzer
// and relay/servo are both marked optional there).
#define PIN_LED_GREEN 1
#define PIN_LED_RED 2
#define PIN_BUZZER 3
#define PIN_RELAY ACTUATION_PIN_UNUSED  // set to a real GPIO if you wired the reject actuator

#define BUZZER_PULSE_MS 80
#define RELAY_PULSE_MS 250

static void configure_output_pin(int pin) {
    if (pin == ACTUATION_PIN_UNUSED) return;
    gpio_config_t cfg = {
        .pin_bit_mask = 1ULL << pin,
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&cfg);
    gpio_set_level(pin, 0);
}

esp_err_t actuation_init(void) {
    configure_output_pin(PIN_LED_GREEN);
    configure_output_pin(PIN_LED_RED);
    configure_output_pin(PIN_BUZZER);
    configure_output_pin(PIN_RELAY);
    ESP_LOGI(TAG, "actuation initialized (buzzer=%s, relay=%s)", PIN_BUZZER == ACTUATION_PIN_UNUSED ? "off" : "on",
              PIN_RELAY == ACTUATION_PIN_UNUSED ? "off" : "on");
    return ESP_OK;
}

void actuation_signal_ok(void) {
    if (PIN_LED_RED != ACTUATION_PIN_UNUSED) gpio_set_level(PIN_LED_RED, 0);
    if (PIN_LED_GREEN != ACTUATION_PIN_UNUSED) gpio_set_level(PIN_LED_GREEN, 1);
}

void actuation_signal_defective(void) {
    if (PIN_LED_GREEN != ACTUATION_PIN_UNUSED) gpio_set_level(PIN_LED_GREEN, 0);
    if (PIN_LED_RED != ACTUATION_PIN_UNUSED) gpio_set_level(PIN_LED_RED, 1);

    if (PIN_BUZZER != ACTUATION_PIN_UNUSED) {
        gpio_set_level(PIN_BUZZER, 1);
        vTaskDelay(pdMS_TO_TICKS(BUZZER_PULSE_MS));
        gpio_set_level(PIN_BUZZER, 0);
    }
    if (PIN_RELAY != ACTUATION_PIN_UNUSED) {
        gpio_set_level(PIN_RELAY, 1);
        vTaskDelay(pdMS_TO_TICKS(RELAY_PULSE_MS));
        gpio_set_level(PIN_RELAY, 0);
    }
}

void actuation_idle(void) {
    if (PIN_LED_GREEN != ACTUATION_PIN_UNUSED) gpio_set_level(PIN_LED_GREEN, 0);
    if (PIN_LED_RED != ACTUATION_PIN_UNUSED) gpio_set_level(PIN_LED_RED, 0);
}
