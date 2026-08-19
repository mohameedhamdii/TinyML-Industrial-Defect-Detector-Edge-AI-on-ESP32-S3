# Hard Bug Writeup: `tensorflow_model_optimization` breaks loading Keras 3 `.keras` files

This is a real bug hit while building and smoke-testing this repo's ML
pipeline (not a hypothetical) -- keeping it as a filled-in example of the
format to use for the Phase 4/5 write-ups the plan asks for (§10, §11),
alongside `hard_bug_writeup_TEMPLATE.md`.

## Symptom

`ml/quantize.py` failed at the very first line of `main()`:

```
TypeError: Could not deserialize class 'Functional' because its parent
module tf_keras.src.models.functional cannot be imported.
ModuleNotFoundError: No module named 'tf_keras.src.models.functional'
```

...while trying to `tf.keras.models.load_model()` a `.keras` file that
`ml/train.py` had, seconds earlier, successfully saved with that exact
same `tf.keras.models.save_model` API, in the same TensorFlow install.
"The file I just wrote can't be read by the function that wrote it" is
the kind of symptom that looks like a corrupted file, not an import-order
bug -- which is what made it worth writing up.

## Root cause

`ml/quantize.py` imported `tensorflow_model_optimization` (needed only for
the `--qat` fallback path, §6.2) at module level, alongside `tensorflow`.
`tensorflow_model_optimization` still targets the legacy standalone
`tf_keras` package internally, and importing it silently redirects
`tf.keras` to route through `tf_keras` for the rest of the process --
including for code paths, like `load_model()`, that have nothing to do
with quantization-aware training and never asked for that.

`tf_keras` doesn't understand the Keras 3 `.keras` serialization format
(`keras.src.models.functional.Functional`) that `ml/train.py` saves with
by default in this TensorFlow version. So any `.keras` file saved by this
repo's own training script became unloadable the moment
`tensorflow_model_optimization` had been imported anywhere earlier in the
process -- regardless of whether `--qat` was ever actually requested.

Confirmed by isolating the two imports:

```python
import tensorflow as tf
m = tf.keras.models.load_model("model.keras")   # works

import tensorflow as tf
import tensorflow_model_optimization
m = tf.keras.models.load_model("model.keras")   # fails, same file
```

## Fix

Moved `import tensorflow_model_optimization as tfmot` from module level
into `apply_qat()`, the one function that actually uses it, with a comment
explaining why the import is scoped there. The default PTQ-only path
(no `--qat` flag -- the common case per §6.1/§6.2) now never imports
`tensorflow_model_optimization` and is unaffected. The float32 model is
also always loaded in `main()` before any possibility of that import
happening, as a second layer of protection against import-order
regressions.

## Why this was worth 15 minutes instead of routing around it

The fast "fix" would have been to just re-save the model in the legacy
`.h5` format and move on. That would have hidden the actual defect (an
unscoped import with a process-global side effect) behind a workaround
that happens to dodge it, and it would have resurfaced the moment anyone
added another `tf.keras.models.load_model()` call anywhere else in the
pipeline after `quantize.py --qat` had run once in the same process (e.g.
in a notebook, or in `benchmark_architectures.py`'s subprocess-per-variant
loop, where import order across variants isn't obviously controlled).
Fixing the actual scoping bug means it can't recur elsewhere in the repo.

## Takeaway for the interview answer (§10)

"I hit an error where a script couldn't load the exact file it had just
saved. Traced it to an unrelated import elsewhere in the same file
silently swapping out which Keras implementation `tf.keras` pointed to
for the rest of the process. Fixed it by scoping that import to only the
function that actually needs it, and added a regression note explaining
why, so the next person who adds an import to this file doesn't
reintroduce it."
