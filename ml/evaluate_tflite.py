"""
Evaluate a quantized .tflite model through the Python LiteRT interpreter,
using the identical metric set as evaluate.py, so float32-vs-int8 accuracy
cost (§6.2 decision input) is a direct, apples-to-apples comparison.

This also IS the Python-side half of the model equivalence check in §9.2 --
testing/model_equivalence_check.py imports the interpreter-running logic
from here and diffs its outputs against on-device outputs on identical
inputs.

Usage:
    python ml/evaluate_tflite.py --model runs/custom_cnn_w1.0/model_int8.tflite \
        --track a --data-root /path/to/kaggle/casting --out runs/custom_cnn_w1.0/eval_report_int8.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data.track_a_casting import LABELS as LABELS_A
from data.track_a_casting import load_track_a
from data.track_b_custom import LABELS as LABELS_B
from data.track_b_custom import load_track_b


def load_interpreter(tflite_path: str) -> tf.lite.Interpreter:
    interp = tf.lite.Interpreter(model_path=tflite_path)
    interp.allocate_tensors()
    return interp


def run_interpreter_on_batch(interp: tf.lite.Interpreter, images: np.ndarray) -> np.ndarray:
    """images: float32 [N, H, W, 3] in [0, 1]. Quantizes to the model's
    input scale/zero-point, runs one-by-one (LiteRT Micro has no batching
    either, so this mirrors on-device behavior), and dequantizes outputs."""
    input_details = interp.get_input_details()[0]
    output_details = interp.get_output_details()[0]
    in_scale, in_zero_point = input_details["quantization"]
    out_scale, out_zero_point = output_details["quantization"]

    results = []
    for img in images:
        if input_details["dtype"] == np.int8:
            quantized = (img / in_scale + in_zero_point).astype(np.int8)
        else:
            quantized = img.astype(input_details["dtype"])
        interp.set_tensor(input_details["index"], quantized[np.newaxis, ...])
        interp.invoke()
        raw_out = interp.get_tensor(output_details["index"])[0]
        if output_details["dtype"] == np.int8:
            dequantized = (raw_out.astype(np.float32) - out_zero_point) * out_scale
        else:
            dequantized = raw_out.astype(np.float32)
        results.append(dequantized)
    return np.array(results)


def evaluate_tflite(interp: tf.lite.Interpreter, test_ds, labels: list[str]) -> dict:
    y_true, y_pred_probs = [], []
    for x, y in test_ds:
        probs = run_interpreter_on_batch(interp, x.numpy())
        y_true.append(np.argmax(y.numpy(), axis=1))
        y_pred_probs.append(probs)
    y_true = np.concatenate(y_true)
    y_pred_probs = np.concatenate(y_pred_probs)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(labels))), zero_division=0
    )
    return {
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "accuracy": float((y_true == y_pred).mean()),
        "per_class": {
            labels[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(labels))
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="path to .tflite model")
    p.add_argument("--track", choices=["a", "b"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    interp = load_interpreter(args.model)

    if args.track == "a":
        splits = load_track_a(args.data_root, image_size=args.image_size)
        labels = LABELS_A
    else:
        splits = load_track_b(args.data_root, image_size=args.image_size)
        labels = LABELS_B

    report = evaluate_tflite(interp, splits.test, labels)
    print(json.dumps(report, indent=2))

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {out_path}")
    print(
        "Compare 'accuracy' against the float32 report from evaluate.py. "
        "If the gap is >2-3 points, re-run ml/quantize.py with --qat (§6.2)."
    )


if __name__ == "__main__":
    main()
