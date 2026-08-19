idf_component_register(
    SRCS "app_main.c" "state_machine.c"
    INCLUDE_DIRS "."
    REQUIRES camera_driver preprocess inference postprocess actuation trigger telemetry model esp_timer nvs_flash
)
