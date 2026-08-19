"""
Quantization & conversion to LiteRT Micro format (plan §6).

Default path: post-training full-integer quantization (int8), representative
dataset drawn from 100-500 training samples (§6.1). This is required for
LiteRT Micro's optimized int8 kernels and to fit the flash/RAM budget.

--qat triggers the quantization-aware-training fallback (§6.2): only use
this if plain PTQ costs more than ~2-3 accuracy points versus the float32
baseline -- run evaluate.py on both .tflite outputs and compare before
deciding you need this flag. Document the decision either way; per the
plan, "measured PTQ drop, decided whether QAT was warranted" is itself the
engineering narrative worth writing up.

Usage:
    python ml/quantize.py --model runs/custom_cnn_w1.0/model.keras \
        --track a --data-root /path/to/kaggle/casting \
        --out runs/custom_cnn_w1.0/model_int8.tflite
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data.track_a_casting import load_track_a
from data.track_b_custom import load_track_b


def make_representative_dataset(train_ds: tf.data.Dataset, n_samples: int = 300):
    """Generator yielding single-image batches for the converter's
    calibration pass. Must NOT be skipped (§6.3) -- without it the
    converter silently falls back to a less-optimized quantization scheme
    instead of erroring, which is the kind of failure that's easy to miss."""

    def gen():
        count = 0
        for batch_x, _ in train_ds.unbatch().batch(1):
            if count >= n_samples:
                break
            yield [batch_x]
            count += 1

    return gen


def convert_ptq_int8(model: tf.keras.Model, representative_ds, out_path: pathlib.Path) -> bytes:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_ds
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    out_path.write_bytes(tflite_model)
    return tflite_model


def apply_qat(model: tf.keras.Model, train_ds: tf.data.Dataset, val_ds: tf.data.Dataset, epochs: int = 5) -> tf.keras.Model:
    """QAT fallback (§6.2). Wraps the whole model with fake-quantization
    nodes and fine-tunes briefly so weights adapt to quantized inference
    before the final PTQ conversion pass.

    Import is deliberately local to this function, not at module level:
    tensorflow_model_optimization silently routes tf.keras through the
    legacy standalone tf_keras package on import, which then fails to
    deserialize .keras files saved by the modern Keras 3 format used
    throughout this repo (train.py's model.save() included) --
    ModuleNotFoundError: tf_keras.src.models.functional. Loading the
    float32 model in main() BEFORE this import runs (see call order below)
    sidesteps the whole problem; keeping the import scoped here means the
    plain-PTQ default path (no --qat) never touches tfmot at all.
    """
    import tensorflow_model_optimization as tfmot

    qat_model = tfmot.quantization.keras.quantize_model(model)
    qat_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    qat_model.fit(train_ds, validation_data=val_ds, epochs=epochs)
    return qat_model


def report_size(tflite_bytes: bytes, arena_estimate_kb: tuple[int, int] = (20, 100)) -> None:
    size_kb = len(tflite_bytes) / 1024
    print(f"Model file size: {size_kb:.1f} KB (target: <100-150 KB, §6.4)")
    print(
        f"Tensor arena: NOT measured here -- expect roughly "
        f"{arena_estimate_kb[0]}-{arena_estimate_kb[1]} KB for a CNN this size, "
        f"but §6.4 is explicit that this must be measured empirically, not "
        f"assumed. Run testing/arena_sizing_harness.py against real device logs."
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="path to float32 .keras model")
    p.add_argument("--track", choices=["a", "b"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--representative-samples", type=int, default=300)
    p.add_argument("--qat", action="store_true", help="apply QAT fallback before final conversion (§6.2)")
    p.add_argument("--qat-epochs", type=int, default=5)
    p.add_argument("--out", required=True, help="output .tflite path")
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)

    if args.track == "a":
        splits = load_track_a(args.data_root, image_size=args.image_size)
    else:
        splits = load_track_b(args.data_root, image_size=args.image_size)

    if args.qat:
        print(f"Applying QAT fallback ({args.qat_epochs} fine-tune epochs)...")
        model = apply_qat(model, splits.train, splits.val, epochs=args.qat_epochs)

    representative_ds = make_representative_dataset(splits.train, n_samples=args.representative_samples)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tflite_bytes = convert_ptq_int8(model, representative_ds, out_path)
    report_size(tflite_bytes)
    print(f"Saved quantized model to {out_path}")
    print(
        "\nNext: run ml/evaluate_tflite.py to check accuracy cost vs. the float32 "
        "baseline. If it dropped >2-3 points, re-run this script with --qat."
    )


if __name__ == "__main__":
    main()
