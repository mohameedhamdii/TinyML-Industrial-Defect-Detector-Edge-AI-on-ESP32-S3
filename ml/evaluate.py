"""
Full float32-baseline evaluation (plan §5.4: evaluate fully -- confusion
matrix, precision/recall/F1, ROC-AUC -- *before* touching quantization, so
there's a clean baseline to measure quantization's accuracy cost against).

Also doubles as the FAR/FRR report for §9.3, since false-accept and
false-reject are just the two off-diagonal cells of a binary confusion
matrix read with "defective" as the positive class.

Usage:
    python ml/evaluate.py --model runs/custom_cnn_w1.0/model.keras \
        --track a --data-root /path/to/kaggle/casting --out runs/custom_cnn_w1.0/eval_report.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from data.track_a_casting import LABELS as LABELS_A
from data.track_a_casting import load_track_a
from data.track_b_custom import LABELS as LABELS_B
from data.track_b_custom import load_track_b


def evaluate(model: tf.keras.Model, test_ds: tf.data.Dataset, labels: list[str]) -> dict:
    y_true, y_pred_probs = [], []
    for x, y in test_ds:
        probs = model.predict(x, verbose=0)
        y_true.append(np.argmax(y.numpy(), axis=1))
        y_pred_probs.append(probs)
    y_true = np.concatenate(y_true)
    y_pred_probs = np.concatenate(y_pred_probs)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(labels))), zero_division=0
    )

    defect_idx = labels.index("defective")
    ok_idx = labels.index("ok")
    # False accept: true label defective, predicted ok.
    false_accepts = int(cm[defect_idx, ok_idx])
    # False reject: true label ok, predicted defective.
    false_rejects = int(cm[ok_idx, defect_idx])
    n_defective = int(cm[defect_idx].sum())
    n_ok = int(cm[ok_idx].sum())

    try:
        auc = float(roc_auc_score(y_true, y_pred_probs[:, defect_idx]))
    except ValueError:
        auc = None  # degenerate if test set is single-class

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
        "roc_auc_defective": auc,
        "false_accept_rate": false_accepts / n_defective if n_defective else None,
        "false_reject_rate": false_rejects / n_ok if n_ok else None,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "n_defective": n_defective,
        "n_ok": n_ok,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--track", choices=["a", "b"], required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)

    if args.track == "a":
        splits = load_track_a(args.data_root, image_size=args.image_size)
        labels = LABELS_A
    else:
        splits = load_track_b(args.data_root, image_size=args.image_size)
        labels = LABELS_B

    report = evaluate(model, splits.test, labels)
    print(json.dumps(report, indent=2))

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report to {out_path}")
    print(
        f"\nFalse-accept rate (defect -> OK, the costly direction): "
        f"{report['false_accept_rate']}\n"
        f"False-reject rate (OK -> defect): {report['false_reject_rate']}"
    )


if __name__ == "__main__":
    main()
