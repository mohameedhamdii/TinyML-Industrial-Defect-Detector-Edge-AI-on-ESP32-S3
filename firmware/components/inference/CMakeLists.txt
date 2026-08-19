# LiteRT Micro (plan §7.1) -- vendored directly from
# github.com/espressif/esp-tflite-micro into
# firmware/components/esp-tflite-micro (see that directory's own README
# for upstream details) rather than resolved via the IDF Component
# Registry, since component-manager registry access wasn't available in
# the environment this was built in. If you have registry access, you can
# switch to a managed dependency instead -- functionally equivalent.
idf_component_register(
    SRCS "inference.cpp"
    INCLUDE_DIRS "include"
    REQUIRES esp_timer freertos model esp-tflite-micro
)

# TFLite Micro is C++17.
target_compile_options(${COMPONENT_LIB} PRIVATE -std=gnu++17 -fno-rtti)
