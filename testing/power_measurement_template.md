# Power Measurement Protocol (§9.5)

This one can't be scripted from here — it needs a USB power meter or an
INA219 breakout wired inline with the board's supply. Fill this in once you
run it on hardware; it's what turns "optimized power usage" from a design
claim into a number for §10 and the README.

## Equipment
- [ ] USB power meter (e.g. inline USB-C power meter) **or** INA219 breakout
      + host MCU/logger
- [ ] Board under test: Seeed XIAO ESP32S3 Sense (or whichever you landed on, §3.1)
- [ ] Stable 5V supply (bench supply or USB, not battery, for repeatable readings)

## Procedure
1. **Idle baseline.** Board in `IDLE` state (§7.4), radios off (standalone
   mode, §2), no active inference. Record current draw for at least 30s,
   take the mean.
2. **Active-inference draw.** Trigger inference cycles back-to-back (or as
   fast as the physical rig allows) for at least 30s. Record mean and peak
   current during the `INFERRING` state specifically, if your meter can
   correlate against the state-machine LED/GPIO indicator — otherwise
   report whole-cycle average and note the limitation.
3. **If you implemented §7.5 power management** (camera power-down between
   triggers, light-sleep in `IDLE`): repeat steps 1-2 with it disabled, to
   get a genuine before/after delta rather than just one number.
4. Convert to mW: `mW = V x mA` (V is your measured/regulated supply
   voltage, not the nominal 5V, if your meter reports actual rail voltage).

## Results (fill in after bench measurement)

| Condition | Current (mA) | Voltage (V) | Power (mW) |
|---|---|---|---|
| Idle | | | |
| Active inference (mean) | | | |
| Active inference (peak) | | | |
| Idle, power mgmt OFF (§7.5 before/after, if applicable) | | | |
| Idle, power mgmt ON | | | |

## Estimated battery life (optional, if battery-powered is a target)
Given a candidate battery capacity (mAh) and a duty cycle assumption
(fraction of time in `IDLE` vs. `INFERRING` for your expected trigger
rate), estimate runtime:

```
runtime_hours = battery_mAh / (duty_idle * idle_mA + duty_active * active_mA)
```

Document the duty-cycle assumption explicitly — it's the part of this
estimate someone will reasonably push back on in an interview.
