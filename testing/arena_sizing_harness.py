"""
Empirical tensor-arena sizing harness (plan §6.4): "don't guess this
number, measure it empirically with a small binary-search harness around
AllocateTensors() to find the minimal safe arena size, and record it."

This is the host-side driver. It works by repeatedly flashing (or, faster,
soft-resetting via a debug command over serial) a firmware debug build with
a candidate arena size baked in via a build-time define, and reading back
PASS/FAIL from the device's boot log.

Firmware side contract (see firmware/components/inference/inference.cpp,
guarded by INFERENCE_ARENA_PROBE):
  - Reads kTensorArenaSize from a compile-time define (passed via
    `idf.py build -DARENA_PROBE_SIZE=<bytes>`).
  - Attempts interpreter.AllocateTensors().
  - Prints exactly one line: "ARENA_PROBE:OK" or "ARENA_PROBE:FAIL" to
    the serial console, then halts (does not proceed to normal operation).

This script does NOT invoke idf.py itself (toolchain/build environment is
project-specific) -- it's structured as a callback so you can wire it to
whatever your actual build+flash+read-serial invocation looks like.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

ProbeFn = Callable[[int], bool]  # takes arena size in bytes, returns True if AllocateTensors() succeeded


@dataclass
class ArenaSearchResult:
    minimal_safe_bytes: int
    probes_run: int
    history: list[tuple[int, bool]]


def binary_search_arena_size(
    probe: ProbeFn,
    lower_bound_bytes: int = 8 * 1024,
    upper_bound_bytes: int = 512 * 1024,
    tolerance_bytes: int = 512,
) -> ArenaSearchResult:
    """Standard binary search for the minimal arena size where AllocateTensors()
    succeeds. Assumes monotonicity (if size S works, every size > S also
    works) which holds for LiteRT Micro's arena allocator.

    First confirms the upper bound actually works and the lower bound
    actually fails, so a bad bracket fails loudly instead of returning a
    silently wrong answer.
    """
    history: list[tuple[int, bool]] = []

    def run_probe(size: int) -> bool:
        ok = probe(size)
        history.append((size, ok))
        return ok

    if not run_probe(upper_bound_bytes):
        raise RuntimeError(
            f"Upper bound {upper_bound_bytes} bytes failed AllocateTensors() -- "
            "raise --upper-bound (model may be larger than expected, or SRAM/PSRAM "
            "placement is wrong)."
        )
    if run_probe(lower_bound_bytes):
        raise RuntimeError(
            f"Lower bound {lower_bound_bytes} bytes already succeeds -- lower "
            "--lower-bound to get a meaningful search."
        )

    lo, hi = lower_bound_bytes, upper_bound_bytes
    while hi - lo > tolerance_bytes:
        mid = (lo + hi) // 2
        mid -= mid % 16  # keep candidates 16-byte aligned, matches typical arena alignment
        if run_probe(mid):
            hi = mid
        else:
            lo = mid

    return ArenaSearchResult(minimal_safe_bytes=hi, probes_run=len(history), history=history)


def make_dummy_probe_for_local_testing() -> ProbeFn:
    """Stand-in probe for exercising this script's search logic without a
    connected board (does NOT reflect a real model's actual arena
    requirement). Wire a real `probe` (idf.py build + flash + read serial
    line) before trusting the result for §10's reported number."""
    TRUE_MINIMUM = 41 * 1024 + 200  # arbitrary stand-in

    def probe(size: int) -> bool:
        return size >= TRUE_MINIMUM

    return probe


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lower-bound", type=int, default=8 * 1024)
    p.add_argument("--upper-bound", type=int, default=512 * 1024)
    p.add_argument("--tolerance", type=int, default=512)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="use the built-in dummy probe instead of real hardware, to sanity-check the search logic itself",
    )
    args = p.parse_args()

    if not args.dry_run:
        raise SystemExit(
            "No real probe wired up. Either pass --dry-run to test the search "
            "logic against a dummy target, or edit main() to call your actual "
            "idf.py build/flash/read-serial sequence as the `probe` callback."
        )

    probe = make_dummy_probe_for_local_testing()
    result = binary_search_arena_size(
        probe,
        lower_bound_bytes=args.lower_bound,
        upper_bound_bytes=args.upper_bound,
        tolerance_bytes=args.tolerance,
    )
    print(f"Minimal safe arena size: {result.minimal_safe_bytes} bytes ({result.minimal_safe_bytes / 1024:.1f} KB)")
    print(f"Probes run: {result.probes_run}")
    for size, ok in result.history:
        print(f"  {size:>8} bytes -> {'OK' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
