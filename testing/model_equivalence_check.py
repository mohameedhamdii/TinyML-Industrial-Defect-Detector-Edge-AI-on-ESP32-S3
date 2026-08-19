"""
Model equivalence check (plan §9.2): run the identical quantized .tflite
through Python's LiteRT interpreter AND through the on-device interpreter,
on the SAME input tensors, and diff the outputs. This separates "my model
is wrong" from "my deployment is wrong" -- two very different bugs.

Protocol:
1. Pick a handful of fixed int8 input tensors (use frames captured from the
   real preprocessing pipeline, not random noise -- you want realistic
   activations).
2. Run each through the Python interpreter here (`run_python_side`).
3. Flash a firmware debug build that dumps raw inference output over serial
   for the same input tensors (feed them in via a debug UART command or a
   compiled-in test-vector array -- see firmware/components/inference,
   INFERENCE_DEBUG_DUMP build flag).
4. Feed the on-device output logs into `compare` below.

Usage:
    python testing/model_equivalence_check.py \
        --model runs/custom_cnn_w1.0/model_int8.tflite \
        --inputs test_vectors/*.bin \
        --device-outputs device_logs/*.txt \
        --out equivalence_report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "ml"))
from evaluate_tflite import load_interpreter


def run_python_side(interp: tf.lite.Interpreter, input_bytes: np.ndarray) -> np.ndarray:
    """input_bytes: int8 array already matching the model's input tensor
    shape (i.e. already run through the golden-reference preprocessing --
    this function tests the MODEL, not preprocessing)."""
    input_details = interp.get_input_details()[0]
    output_details = interp.get_output_details()[0]
    interp.set_tensor(input_details["index"], input_bytes[np.newaxis, ...])
    interp.invoke()
    return interp.get_tensor(output_details["index"])[0]


def parse_device_output_log(path: str) -> np.ndarray:
    """Expects one line of comma-separated int8 logit values, as printed by
    the firmware's INFERENCE_DEBUG_DUMP path (see
    firmware/components/inference/inference.cpp)."""
    text = pathlib.Path(path).read_text().strip()
    values = [int(v) for v in text.split(",")]
    return np.array(values, dtype=np.int8)


def compare(python_out: np.ndarray, device_out: np.ndarray, test_vector_name: str) -> dict:
    if python_out.shape != device_out.shape:
        return {
            "test_vector": test_vector_name,
            "match": False,
            "error": f"shape mismatch: python={python_out.shape} device={device_out.shape}",
        }
    exact_match = np.array_equal(python_out, device_out)
    max_abs_diff = int(np.max(np.abs(python_out.astype(np.int16) - device_out.astype(np.int16))))
    return {
        "test_vector": test_vector_name,
        "match": bool(exact_match),
        "max_abs_diff": max_abs_diff,
        "python_output": python_out.tolist(),
        "device_output": device_out.tolist(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--inputs", required=True, help="glob pattern for int8 input tensor .bin files")
    p.add_argument("--device-outputs", required=True, help="glob pattern for matching device output logs")
    p.add_argument("--input-shape", type=int, nargs=3, default=[96, 96, 3])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    interp = load_interpreter(args.model)

    input_files = sorted(glob.glob(args.inputs))
    device_files = sorted(glob.glob(args.device_outputs))
    if len(input_files) != len(device_files):
        raise ValueError(
            f"Mismatched counts: {len(input_files)} input files vs {len(device_files)} "
            "device output files -- name them so sorted order pairs them up "
            "(e.g. vec001.bin <-> vec001.txt)."
        )
    if not input_files:
        raise ValueError("No files matched --inputs / --device-outputs globs.")

    results = []
    for input_path, device_path in zip(input_files, device_files):
        input_tensor = np.fromfile(input_path, dtype=np.int8).reshape(args.input_shape)
        python_out = run_python_side(interp, input_tensor)
        device_out = parse_device_output_log(device_path)
        results.append(compare(python_out, device_out, pathlib.Path(input_path).stem))

    n_match = sum(r["match"] for r in results)
    print(f"{n_match}/{len(results)} test vectors matched exactly.")
    for r in results:
        if not r["match"]:
            detail = r.get("error") or f"max_abs_diff={r.get('max_abs_diff')}"
            print(f"  MISMATCH: {r['test_vector']} -- {detail}")

    pathlib.Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Saved full report to {args.out}")


if __name__ == "__main__":
    main()
