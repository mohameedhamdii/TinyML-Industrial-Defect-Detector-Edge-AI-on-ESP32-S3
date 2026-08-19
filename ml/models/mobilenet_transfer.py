"""
MobileNetV2 transfer-learning fallback (plan §5.3, option 2). Used if the
custom CNN underperforms or training time is limited -- not the primary
approach, but kept to the same build-signature as custom_cnn.build_custom_cnn
so train.py can swap architectures via one CLI flag.

Note: MobileNetV2's minimum alpha in tf.keras.applications is 0.35, which
matches the plan's recommended alpha range (0.35-0.5) directly.
"""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers


def build_mobilenet_transfer(
    input_shape: tuple[int, int, int] = (96, 96, 3),
    num_classes: int = 2,
    alpha: float = 0.35,
    freeze_base: bool = True,
    name: str = "mobilenetv2_transfer",
) -> tf.keras.Model:
    if alpha not in (0.35, 0.5, 0.75, 1.0, 1.3, 1.4):
        raise ValueError(
            f"alpha={alpha} not a valid tf.keras MobileNetV2 width multiplier; "
            "plan recommends 0.35-0.5, use 0.35 or 0.5."
        )
    # MobileNetV2's ImageNet weights require >=96x96 input; enforce that
    # explicitly rather than letting Keras silently upsample/error late.
    if input_shape[0] < 96 or input_shape[1] < 96:
        raise ValueError(
            f"input_shape={input_shape} too small for ImageNet-pretrained MobileNetV2 "
            "(needs >=96x96). Use the custom CNN for the 64x64 variant instead."
        )

    base = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        alpha=alpha,
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    base.trainable = not freeze_base

    inputs = layers.Input(shape=input_shape, name="input")
    # MobileNetV2 expects [-1, 1]-scaled input; our data pipeline yields
    # [0, 1], so rescale here rather than duplicating that assumption in
    # every data loader.
    x = layers.Rescaling(2.0, offset=-1.0, name="rescale_to_pm1")(inputs)
    x = base(x, training=False if freeze_base else None)
    x = layers.Dropout(0.2, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name=f"{name}_a{alpha}")
    return model


if __name__ == "__main__":
    m = build_mobilenet_transfer(alpha=0.35)
    m.summary()
    print(f"Params: {m.count_params():,}")
