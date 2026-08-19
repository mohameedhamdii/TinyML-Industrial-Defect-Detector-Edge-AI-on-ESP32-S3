"""
System-level test protocol (plan §9.3): fixed physical test set, N trials
per sample under the demo rig, on-device confusion matrix, and -- critically
-- false-accept rate (missed defect) reported SEPARATELY from false-reject
rate (good part flagged bad), since these have asymmetric real-world cost.

This script does not run trials itself (that's you, moving physical parts
under the camera and recording the rig's LED/buzzer verdict) -- it just
turns a trial log into the §10 numbers.

Expected input CSV, one row per trial:
    sample_id,true_label,predicted_label,confidence
    washer_ok_03,ok,ok,0.94
    washer_scratch_01,defective,defective,0.88
    washer_ok_07,ok,defective,0.61

Usage:
    python testing/system_test_protocol.py --trials trial_log.csv --out system_test_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections import Counter


def load_trials(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def compute_report(trials: list[dict]) -> dict:
    labels = sorted({t["true_label"] for t in trials} | {t["predicted_label"] for t in trials})
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t in trials:
        cm[t["true_label"]][t["predicted_label"]] += 1

    n_total = len(trials)
    n_correct = sum(1 for t in trials if t["true_label"] == t["predicted_label"])

    n_defective = sum(1 for t in trials if t["true_label"] == "defective")
    n_ok = sum(1 for t in trials if t["true_label"] == "ok")
    false_accepts = sum(1 for t in trials if t["true_label"] == "defective" and t["predicted_label"] == "ok")
    false_rejects = sum(1 for t in trials if t["true_label"] == "ok" and t["predicted_label"] == "defective")

    per_sample_counts = Counter(t["sample_id"] for t in trials)
    trials_per_sample = dict(per_sample_counts)

    return {
        "n_trials": n_total,
        "n_samples": len(per_sample_counts),
        "trials_per_sample": trials_per_sample,
        "confusion_matrix": cm,
        "accuracy": n_correct / n_total if n_total else None,
        "false_accept_rate": false_accepts / n_defective if n_defective else None,
        "false_reject_rate": false_rejects / n_ok if n_ok else None,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "n_defective_trials": n_defective,
        "n_ok_trials": n_ok,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", required=True, help="CSV of trial results, see module docstring for schema")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    trials = load_trials(args.trials)
    if not trials:
        raise ValueError(f"No trials found in {args.trials}")

    report = compute_report(trials)
    print(json.dumps(report, indent=2))

    pathlib.Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {args.out}")
    print(
        f"\nAccuracy: {report['accuracy']:.3f}  |  "
        f"False-accept rate (costly direction): {report['false_accept_rate']}  |  "
        f"False-reject rate: {report['false_reject_rate']}"
    )
    counts = set(report["trials_per_sample"].values())
    if len(counts) > 1:
        print(
            f"\nNote: trial count per sample is not uniform ({sorted(counts)}). "
            "The plan calls for N trials PER sample -- consider re-running "
            "under-sampled parts before treating this as final."
        )


if __name__ == "__main__":
    main()
