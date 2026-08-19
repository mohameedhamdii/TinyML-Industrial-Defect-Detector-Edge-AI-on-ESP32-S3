# Stretch goal (plan §13, "explicitly out of scope for MVP").
#
# REQUIRES is deliberately conditional on CONFIG_ENABLE_TELEMETRY, not just
# the #ifdef inside telemetry.c: an unconditional REQUIRES on esp_wifi
# pulls the entire WiFi/BT/Thread component tree (and their multi-hundred-
# MB prebuilt-library submodules) into every build, even though the
# standalone/offline build (§2, sdkconfig.defaults leaves this option
# unset) never touches any of it. Gating it here means the default build
# only compiles and links what it actually uses.
#
# Note: REQUIRES is resolved by ESP-IDF's own dependency-graph pass during
# component registration, before generator expressions are evaluated -- a
# plain if()/set() is the correct way to make this conditional, a
# $<BOOL:...> generator expression here would not work.
set(telemetry_requires "")
if(CONFIG_ENABLE_TELEMETRY)
    set(telemetry_requires esp_wifi nvs_flash esp_event)
endif()

idf_component_register(
    SRCS "telemetry.c"
    INCLUDE_DIRS "include"
    REQUIRES ${telemetry_requires}
)
