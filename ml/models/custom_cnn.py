"""
Custom compact CNN (plan §5.3, option 1 -- recommended primary approach).

Design goals, not a canned model: depthwise-separable convs to cut
parameter/MAC count, global average pooling instead of a large dense head
to keep the flatten->dense layer from dominating model size, and a width
multiplier so the exact same architecture function produces the variants
compared in the §6.5 benchmark table.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


def _round_channels(channels: int, width_mult: float, divisor: int = 8) -> int:
    c = int(channels * width_mult)
    c = max(divisor, (c + divisor // 2) // divisor * divisor)
    if c < 0.9 * channels * width_mult:
        c += divisor
    return c


def _ds_conv_block(x: tf.Tensor, filters: int, stride: int, name: str) -> tf.Tensor:
    """Depthwise-separable conv block: depthwise conv -> pointwise conv,
    each followed by BN + ReLU6 (ReLU6 keeps activations well-scaled for
    later int8 quantization, plan §6.1)."""
    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_dw_relu6")(x)
    x = layers.Conv2D(filters, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_pw_relu6")(x)
    return x


def build_custom_cnn(
    input_shape: tuple[int, int, int] = (96, 96, 3),
    num_classes: int = 2,
    width_mult: float = 1.0,
    num_blocks: int = 3,
    name: str = "custom_cnn",
) -> tf.keras.Model:
    """2-4 conv blocks (num_blocks), depthwise-separable, GAP head (§5.3).

    width_mult scales channel counts to produce the size/accuracy variants
    for the §6.5 benchmark table -- e.g. 1.0 and 0.5 are two natural points
    to compare.
    """
    if not 2 <= num_blocks <= 4:
        raise ValueError("plan §5.3 specifies 2-4 conv blocks")

    base_channels = [16, 32, 64, 128][:num_blocks]
    channels = [_round_channels(c, width_mult) for c in base_channels]

    inputs = layers.Input(shape=input_shape, name="input")
    x = layers.Conv2D(channels[0], 3, strides=2, padding="same", use_bias=False, name="stem_conv")(inputs)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(6.0, name="stem_relu6")(x)

    for i, ch in enumerate(channels):
        stride = 2 if i > 0 else 1  # first block after stem keeps resolution, rest downsample
        x = _ds_conv_block(x, ch, stride=stride, name=f"block{i+1}")

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.2, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name=f"{name}_w{width_mult}_b{num_blocks}")
    return model


if __name__ == "__main__":
    m = build_custom_cnn(width_mult=1.0, num_blocks=3)
    m.summary()
    print(f"Params: {m.count_params():,}")
