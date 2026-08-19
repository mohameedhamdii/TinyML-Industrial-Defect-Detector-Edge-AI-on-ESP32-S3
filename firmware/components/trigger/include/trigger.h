// IR/proximity sensor debounce, "part present" detection (plan §7.2, BOM
// §3.2: IR break-beam or reflective proximity sensor standing in for a
// conveyor photoeye). Interrupt-driven with a software debounce window so
// sensor noise or the manual slider (§8) jittering through the beam
// doesn't fire multiple triggers for one physical part.

#pragma once

#include <stdbool.h>

#include "esp_err.h"
#include "freertos/FreeRTOS.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t trigger_init(void);

// Blocks (efficiently -- this is what lets the capture task sleep instead
// of polling, §7.3) until a debounced part-present event fires, or until
// timeout_ticks elapses. Returns true if a part was detected, false on
// timeout (portMAX_DELAY to block forever).
bool trigger_wait_for_part(TickType_t timeout_ticks);

#ifdef __cplusplus
}
#endif
