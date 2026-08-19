"""
Architecture/size/accuracy sweep (plan §6.5): trains + quantizes at least
2-3 variants (e.g. custom CNN at two channel widths, plus whatever Edge
Impulse comparison model you export separately per §5.3 option 3) and
tabulates model size vs. accuracy. This table is meant to go straight into
the README and into interview answers -- keep the CSV around even after
picking a final architecture.

This script only drives the custom_cnn/mobilenet variants trained in this
repo; Edge Impulse's exported model is a separate parallel track (§5.3) --
add its numbers to the output CSV by hand once you've run that comparison.

Usage:
    python ml/benchmark_architectures.py --track a --data-root /path/to/kaggle/casting \
        --out-dir runs/benchmark --epochs 30
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import subprocess
import sys

VARIANTS = [
    {"arch": "custom_cnn", "width_mult": 1.0, "num_blocks": 3, "tag": "custom_cnn_w1.0_b3"},
    {"arch": "custom_cnn", "width_mult": 0.5, "num_blocks": 3, "tag": "custom_cnn_w0.5_b3"},
    {"arch": "custom_cnn", "width_mult": 0.5, "num_blocks": 2, "tag": "custom_cnn_w0.5_b2"},
    {"arch": "mobilenet", "alpha": 0.35, "tag": "mobilenet_a0.35"},
]


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=["a", "b"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--image-size", type=int, default=96)
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    here = pathlib.Path(__file__).parent

    rows = []
    for variant in VARIANTS:
        tag = variant["tag"]
        run_dir = out_dir / tag
        train_cmd = [
            sys.executable, str(here / "train.py"),
            "--track", args.track, "--data-root", args.data_root,
            "--arch", variant["arch"], "--image-size", str(args.image_size),
            "--epochs", str(args.epochs), "--out", str(run_dir),
        ]
        if variant["arch"] == "custom_cnn":
            train_cmd += ["--width-mult", str(variant["width_mult"]), "--num-blocks", str(variant["num_blocks"])]
        else:
            train_cmd += ["--alpha", str(variant["alpha"])]
        run(train_cmd)

        quant_path = run_dir / "model_int8.tflite"
        run([
            sys.executable, str(here / "quantize.py"),
            "--model", str(run_dir / "model.keras"),
            "--track", args.track, "--data-root", args.data_root,
            "--image-size", str(args.image_size), "--out", str(quant_path),
        ])

        eval_int8_path = run_dir / "eval_report_int8.json"
        run([
            sys.executable, str(here / "evaluate_tflite.py"),
            "--model", str(quant_path), "--track", args.track,
            "--data-root", args.data_root, "--image-size", str(args.image_size),
            "--out", str(eval_int8_path),
        ])

        import json

        run_config = json.loads((run_dir / "run_config.json").read_text())
        int8_report = json.loads(eval_int8_path.read_text())

        rows.append({
            "variant": tag,
            "params": run_config["params"],
            "float32_test_accuracy": run_config["test_metrics"].get("accuracy"),
            "int8_test_accuracy": int8_report["accuracy"],
            "accuracy_drop": run_config["test_metrics"].get("accuracy", 0) - int8_report["accuracy"],
            "model_size_kb": round(quant_path.stat().st_size / 1024, 1),
        })

    csv_path = out_dir / "benchmark_table.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved benchmark table to {csv_path}\n")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
