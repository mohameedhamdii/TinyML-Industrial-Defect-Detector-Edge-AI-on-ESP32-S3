#include "state_machine.h"

const char *const kStateNames[STATE_COUNT] = {
    "IDLE",       "PART_DETECTED", "CAPTURING", "PREPROCESSING",
    "INFERRING",  "DECIDING",      "ACTUATING", "LOGGING",
};
