"""
Stage-by-stage latency breakdown (plan §9.4): every state-machine
transition is instrumented with esp_timer timestamps on-device (see
firmware/main/state_machine.c, LATENCY_LOG lines); this script parses the
serial log and reports mean + p95 per stage, not just a single average.

Expected log line format (one per stage transition, printed by the
firmware when built with LATENCY_LOG=1):
    LAT,<cycle_id>,<stage_name>,<duration_us>

e.g.:
    LAT,142,capture,8213
    LAT,142,preprocess,3011
    LAT,142,inference,41822
    LAT,142,decision,412
    LAT,143,capture,8190
    ...

Usage:
    python testing/latency_report.py --log serial_capture.log --out latency_report.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
from collections import defaultdict

_LINE_RE = re.compile(r"^LAT,(\d+),([a-zA-Z_]+),(\d+)$")


def parse_log(path: str) -> dict[str, list[int]]:
    stage_durations_us: dict[str, list[int]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            m = _LINE_RE.match(line.strip())
            if not m:
                continue
            _, stage, duration_us = m.groups()
            stage_durations_us[stage].append(int(duration_us))
    return stage_durations_us


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f, c = int(k), min(int(k) + 1, len(ordered) - 1)
    if f == c:
        return float(ordered[f])
    return ordered[f] + (ordered[c] - ordered[f]) * (k - f)


def summarize(stage_durations_us: dict[str, list[int]]) -> dict:
    stage_stats = {}
    for stage, durations in stage_durations_us.items():
        stage_stats[stage] = {
            "n": len(durations),
            "mean_ms": statistics.mean(durations) / 1000,
            "p95_ms": percentile(durations, 95) / 1000,
            "min_ms": min(durations) / 1000,
            "max_ms": max(durations) / 1000,
        }

    known_pipeline_stages = ["capture", "preprocess", "inference", "decision"]
    n_cycles = min((stage_stats[s]["n"] for s in known_pipeline_stages if s in stage_stats), default=0)
    total_mean_ms = sum(stage_stats[s]["mean_ms"] for s in known_pipeline_stages if s in stage_stats)
    total_p95_ms = sum(stage_stats[s]["p95_ms"] for s in known_pipeline_stages if s in stage_stats)

    return {
        "stages": stage_stats,
        "pipeline_total": {
            "n_cycles": n_cycles,
            "sum_of_stage_means_ms": total_mean_ms,
            "sum_of_stage_p95s_ms": total_p95_ms,
            "note": (
                "sum_of_stage_p95s is a conservative upper estimate, not the "
                "true end-to-end p95 (stage p95s don't necessarily co-occur "
                "in the same cycle) -- also compute true per-cycle end-to-end "
                "latency separately if you have capture-to-decision cycle IDs."
            ),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", required=True, help="serial capture log containing LAT,... lines")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    stage_durations = parse_log(args.log)
    if not stage_durations:
        raise ValueError(f"No LAT,... lines found in {args.log} -- check LATENCY_LOG build flag and log format.")

    report = summarize(stage_durations)
    print(json.dumps(report, indent=2))

    pathlib.Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.out}")

    targets_ms = {"p95": 150, "stretch_p95": 80}
    total_p95 = report["pipeline_total"]["sum_of_stage_p95s_ms"]
    verdict = "PASS" if total_p95 <= targets_ms["p95"] else "MISS"
    stretch = "PASS" if total_p95 <= targets_ms["stretch_p95"] else "miss"
    print(f"\nvs. target (<150ms p95, §1.3): {verdict} ({total_p95:.1f} ms)")
    print(f"vs. stretch target (<80ms p95): {stretch}")


if __name__ == "__main__":
    main()
