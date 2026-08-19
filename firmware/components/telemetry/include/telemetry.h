// Stretch-goal telemetry (plan §13): push cycle results somewhere over
// WiFi. Explicitly out of scope for the MVP -- the plan is clear that
// getting standalone offline operation right (§2) is the actual point of
// a TinyML project, and telemetry is additive polish only after that
// works. Gated behind CONFIG_ENABLE_TELEMETRY (Kconfig) so it costs
// nothing -- no WiFi stack linked in, no radio powered -- in the default
// build.

#pragma once

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// No-op unless CONFIG_ENABLE_TELEMETRY is set. Connects WiFi in station
// mode using credentials from Kconfig (menuconfig -> Telemetry).
esp_err_t telemetry_init(void);

// No-op unless CONFIG_ENABLE_TELEMETRY is set and telemetry_init()
// succeeded. Fire-and-forget: does not block the actuation task waiting
// on network I/O, and a failed send is logged, not retried -- telemetry
// must never be able to stall or affect the pass/fail decision path.
void telemetry_report(unsigned cycle_id, const char *label, float confidence);

#ifdef __cplusplus
}
#endif
