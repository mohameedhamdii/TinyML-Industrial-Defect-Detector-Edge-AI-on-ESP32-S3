// LED/buzzer/relay GPIO driver (plan §7.2, BOM §3.2). Drives the pass/fail
// indicator and the optional reject actuator (relay or micro-servo).
// Buzzer and relay/servo are optional per the BOM -- both are no-ops if
// their GPIO is left at ACTUATION_PIN_UNUSED.

#pragma once

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACTUATION_PIN_UNUSED (-1)

esp_err_t actuation_init(void);

// Drives the green LED (and clears red), no buzzer.
void actuation_signal_ok(void);

// Drives the red LED, sounds the buzzer briefly (if configured), and pulses
// the reject relay/servo (if configured) to simulate pushing the bad part
// off the line.
void actuation_signal_defective(void);

// Clears all indicators -- called on IDLE re-entry (§7.4).
void actuation_idle(void);

#ifdef __cplusplus
}
#endif
