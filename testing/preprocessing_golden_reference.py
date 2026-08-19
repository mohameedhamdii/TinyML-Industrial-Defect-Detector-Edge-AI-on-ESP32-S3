"""
Preprocessing golden reference (plan §9.1).

This must replicate the on-device preprocess component
(firmware/components/preprocess/preprocess.c) bit-for-bit: same crop
rectangle, same resize algorithm, same normalization, same int8
quantization rounding. Any mismatch here is a preprocessing bug caught
before it gets misattributed to "the model."

Usage (compare a buffer dumped from the device against this reference):
    python testing/preprocessing_golden_reference.py \
        --input captured_frame.raw --width 240 --height 240 \
        --device-output device_preprocessed.bin \
        --image-size 96 --input-scale 0.0078125 --input-zero-point -128

The device-side dump format (raw int8, row-major, HWC) must match what
preprocess.c writes when built with PREPROCESS_DEBUG_DUMP=1 -- see the
comment in that file.
"""

from __future__ import annotations

import argparse

import numpy as np


def preprocess_golden(
    raw_rgb888: np.ndarray,  # [H, W, 3] uint8, as captured by the OV2640
    crop_box: tuple[int, int, int, int],  # (x0, y0, x1, y1)
    target_size: int,
    input_scale: float,
    input_zero_point: int,
) -> np.ndarray:
    """Must match firmware/components/preprocess/preprocess.c step-for-step:
    1. Crop to the fixed field-of-view box (rig is stationary, §8, so this
       box is a constant, not detected per-frame).
    2. Nearest-neighbor resize to target_size x target_size -- NOT bilinear.
       ESP32-S3 preprocessing uses nearest-neighbor for speed/determinism;
       if you change the on-device resize algorithm, change this function
       to match, don't let them drift.
    3. Normalize to [0, 1] float.
    4. Quantize to int8 using the model's actual input scale/zero-point
       (read from the .tflite, not assumed -- pass them in explicitly).
    """
    x0, y0, x1, y1 = crop_box
    cropped = raw_rgb888[y0:y1, x0:x1, :]

    src_h, src_w = cropped.shape[:2]
    row_idx = (np.arange(target_size) * src_h / target_size).astype(np.int32).clip(0, src_h - 1)
    col_idx = (np.arange(target_size) * src_w / target_size).astype(np.int32).clip(0, src_w - 1)
    resized = cropped[row_idx][:, col_idx]

    normalized = resized.astype(np.float32) / 255.0
    quantized = np.round(normalized / input_scale + input_zero_point)
    quantized = np.clip(quantized, -128, 127).astype(np.int8)
    return quantized


def load_raw_rgb888(path: str, width: int, height: int) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    expected = width * height * 3
    if data.size != expected:
        raise ValueError(f"{path}: expected {expected} bytes ({width}x{height}x3), got {data.size}")
    return data.reshape(height, width, 3)


def compare_against_device(golden: np.ndarray, device_dump_path: str) -> None:
    device_bytes = np.fromfile(device_dump_path, dtype=np.int8).reshape(golden.shape)
    mismatches = np.count_nonzero(golden != device_bytes)
    total = golden.size
    max_abs_diff = int(np.max(np.abs(golden.astype(np.int16) - device_bytes.astype(np.int16))))
    print(f"Compared {total} bytes: {mismatches} mismatches, max abs diff {max_abs_diff}")
    if mismatches == 0:
        print("MATCH: on-device preprocessing is bit-exact with the golden reference.")
    else:
        print(
            "MISMATCH: check crop box, resize algorithm, and rounding mode "
            "(round-half-up vs round-half-to-even can differ between numpy and C)."
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="raw RGB888 capture from the device, row-major HWC")
    p.add_argument("--width", type=int, required=True, help="captured frame width before crop")
    p.add_argument("--height", type=int, required=True, help="captured frame height before crop")
    p.add_argument("--crop", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), required=True)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--input-scale", type=float, required=True, help="from tflite input_details['quantization']")
    p.add_argument("--input-zero-point", type=int, required=True)
    p.add_argument("--device-output", default=None, help="optional: int8 dump from the device to diff against")
    args = p.parse_args()

    raw = load_raw_rgb888(args.input, args.width, args.height)
    golden = preprocess_golden(
        raw, tuple(args.crop), args.image_size, args.input_scale, args.input_zero_point
    )
    print(f"Golden output shape: {golden.shape}, dtype: {golden.dtype}")

    if args.device_output:
        compare_against_device(golden, args.device_output)
    else:
        out_path = "golden_preprocessed.bin"
        golden.tofile(out_path)
        print(f"No --device-output given; wrote golden buffer to {out_path} for later comparison.")


if __name__ == "__main__":
    main()
