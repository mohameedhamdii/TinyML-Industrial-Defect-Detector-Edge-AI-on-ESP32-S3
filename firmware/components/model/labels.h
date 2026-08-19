// PLACEHOLDER -- regenerated alongside model_data.h by
// ml/convert_to_c_array.py, so the label order here can never silently
// drift from the trained model's actual output order.
//
// Deliberately plain C (not constexpr): this header is included from both
// main/app_main.c (compiled as C) and inference.cpp (C++) -- constexpr
// compiles fine in C++ but fails C compilation with a cryptic
// "expected ';' before ..." error. #define + a plain array is valid in
// both languages.

#pragma once

#define kNumLabels 2
static const char *const kLabels[kNumLabels] = {
    "ok",
    "defective",
};
