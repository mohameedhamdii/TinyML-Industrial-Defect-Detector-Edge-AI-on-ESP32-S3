#!/usr/bin/env bash
# Downloads Track A (plan §4.1) -- requires the Kaggle CLI and API
# credentials (~/.kaggle/kaggle.json). See
# https://github.com/Kaggle/kaggle-api#api-credentials if you haven't set
# that up before.
set -euo pipefail

OUT_DIR="${1:-data/track_a}"
mkdir -p "$OUT_DIR"

if ! command -v kaggle &> /dev/null; then
    echo "kaggle CLI not found. Install with: pip install kaggle" >&2
    exit 1
fi

kaggle datasets download -d ravirajsinh45/real-life-industrial-dataset-of-casting-product -p "$OUT_DIR"
cd "$OUT_DIR"
unzip -q -o real-life-industrial-dataset-of-casting-product.zip

echo "Downloaded and unzipped to $OUT_DIR"
echo "Expected by ml/data/track_a_casting.py: $OUT_DIR/casting_data/casting_data/{train,test}/{ok_front,def_front}/"
