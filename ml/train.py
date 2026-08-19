"""
Training entry point (plan §5.4).

Class-weighted crossentropy (§4.6 -- defects are the minority class even in
a controlled dataset, don't assume balance), Adam, early stopping on
validation loss, ~30-50 epochs, augmentation from §4.4 applied to train only.

Usage:
    python ml/train.py --track a --data-root /path/to/kaggle/casting \
        --arch custom_cnn --width-mult 1.0 --num-blocks 3 --image-size 96 \
        --epochs 40 --out runs/custom_cnn_w1.0

    python ml/train.py --track b --data-root /path/to/track_b_captures \
        --arch mobilenet --alpha 0.35 --image-size 96 \
        --epochs 40 --out runs/mobilenet_a0.35 \
        --init-from runs/custom_cnn_w1.0/model.keras   # fine-tune Track A model on Track B (Phase 4)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data.augmentation import apply_augmentation_with_blur, build_augmentation_pipeline
from data.track_a_casting import LABELS as LABELS_A
from data.track_a_casting import load_track_a
from data.track_b_custom import LABELS as LABELS_B
from data.track_b_custom import load_track_b
from models.custom_cnn import build_custom_cnn
from models.mobilenet_transfer import build_mobilenet_transfer


def compute_class_weights(class_counts: dict[str, int]) -> dict[int, float]:
    """Inverse-frequency class weighting (§4.6)."""
    total = sum(class_counts.values())
    n_classes = len(class_counts)
    weights = {}
    for i, (_, count) in enumerate(class_counts.items()):
        weights[i] = total / (n_classes * max(count, 1))
    return weights


def build_model(args: argparse.Namespace, num_classes: int) -> tf.keras.Model:
    input_shape = (args.image_size, args.image_size, 3)
    if args.arch == "custom_cnn":
        return build_custom_cnn(
            input_shape=input_shape,
            num_classes=num_classes,
            width_mult=args.width_mult,
            num_blocks=args.num_blocks,
        )
    elif args.arch == "mobilenet":
        return build_mobilenet_transfer(
            input_shape=input_shape,
            num_classes=num_classes,
            alpha=args.alpha,
            freeze_base=not args.finetune_base,
        )
    raise ValueError(f"Unknown --arch {args.arch}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=["a", "b"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--arch", choices=["custom_cnn", "mobilenet"], default="custom_cnn")
    p.add_argument("--width-mult", type=float, default=1.0, help="custom_cnn only")
    p.add_argument("--num-blocks", type=int, default=3, help="custom_cnn only, 2-4")
    p.add_argument("--alpha", type=float, default=0.35, help="mobilenet only")
    p.add_argument("--finetune-base", action="store_true", help="mobilenet only: unfreeze base network")
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8, help="early-stopping patience on val_loss")
    p.add_argument("--init-from", default=None, help="path to a .keras model to warm-start weights from (Phase 4 fine-tuning)")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out", required=True, help="output directory for model + training report")
    args = p.parse_args()

    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.track == "a":
        splits = load_track_a(args.data_root, image_size=args.image_size, batch_size=args.batch_size, seed=args.seed)
        labels = LABELS_A
    else:
        splits = load_track_b(args.data_root, image_size=args.image_size, batch_size=args.batch_size, seed=args.seed)
        labels = LABELS_B

    print(f"Class counts: {splits.class_counts}")
    class_weights = compute_class_weights(splits.class_counts)
    print(f"Class weights (inverse-frequency, §4.6): {class_weights}")

    aug_pipeline = build_augmentation_pipeline()
    train_ds = apply_augmentation_with_blur(splits.train, aug_pipeline, batch_size=args.batch_size, seed=args.seed)

    if args.init_from:
        print(f"Warm-starting from {args.init_from}")
        model = tf.keras.models.load_model(args.init_from)
    else:
        model = build_model(args, num_classes=len(labels))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(out_dir / "best.keras"), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(out_dir / "training_log.csv")),
    ]

    history = model.fit(
        train_ds,
        validation_data=splits.val,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    model.save(out_dir / "model.keras")

    test_metrics = model.evaluate(splits.test, return_dict=True)
    print(f"Test metrics: {test_metrics}")

    with open(out_dir / "run_config.json", "w") as f:
        json.dump(
            {
                "args": vars(args),
                "labels": labels,
                "class_counts": splits.class_counts,
                "class_weights": class_weights,
                "test_metrics": test_metrics,
                "final_epoch": len(history.history["loss"]),
                "params": model.count_params(),
            },
            f,
            indent=2,
        )
    print(f"Saved model + run config to {out_dir}")


if __name__ == "__main__":
    main()
