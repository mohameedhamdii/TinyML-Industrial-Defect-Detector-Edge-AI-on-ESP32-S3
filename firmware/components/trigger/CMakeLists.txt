idf_component_register(
    SRCS "trigger.c"
    INCLUDE_DIRS "include"
    REQUIRES driver esp_timer freertos
)
