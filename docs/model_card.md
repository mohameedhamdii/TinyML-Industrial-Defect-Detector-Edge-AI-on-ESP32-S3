# Model Card

Fill in after Phase 4/5 (plan §10/§11). Numbers below are the exact fields
`ml/train.py`'s `run_config.json`, `ml/evaluate.py`'s report, and
`testing/*.py`'s reports already produce -- this card is mostly a matter of
copying them here, not re-deriving anything.

## Architecture

- **Type:** custom depthwise-separable CNN (`ml/models/custom_cnn.py`) or
  MobileNetV2 transfer (`ml/models/mobilenet_transfer.py`) -- state which,
  and the exact hyperparameters (`width_mult`/`num_blocks` or `alpha`)
- **Input:** <image_size>x<image_size>x3, int8 quantized
- **Output:** 2 classes (ok, defective), softmax
- **Parameter count:** from `run_config.json`
- **Quantization:** PTQ int8 (§6.1) or PTQ+QAT (§6.2) -- state which, and
  why (link to the accuracy-drop comparison that justified it if QAT was
  used)
- **Model file size:** from `ml/quantize.py` output
- **Tensor arena size:** from `testing/arena_sizing_harness.py` -- the
  *measured* number, not the placeholder in `inference.cpp`

## Training data

See `dataset_card.md`. State which track(s) this specific model was
trained on (Track A only, Track B only, or Track A pretrain -> Track B
fine-tune per §4.1/Phase 4).

## Performance

| Metric | Float32 baseline | Quantized (int8) |
|---|---|---|
| Test accuracy | | |
| Precision (defective) | | |
| Recall (defective) | | |
| F1 (defective) | | |
| ROC-AUC | | |

From `ml/evaluate.py` and `ml/evaluate_tflite.py` reports.

## System-level performance (on physical rig, §9.3)

| Metric | Value |
|---|---|
| False-accept rate (defect misclassified OK) | |
| False-reject rate (OK misclassified defect) | |
| End-to-end latency, mean | |
| End-to-end latency, p95 | |

From `testing/system_test_protocol.py` and `testing/latency_report.py`.

## Known limitations

- State the honest ones: dataset size, lighting sensitivity, object types
  actually tested, defect types actually represented in training data
  vs. defect types the system claims to catch.
- False-accept vs. false-reject tradeoff and why the debounce threshold
  (`main/app_main.c`, `DEBOUNCE_CONFIDENCE_THRESHOLD`) was set where it
  was.
