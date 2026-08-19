#!/usr/bin/env bash
# Python environment setup for the ml/ pipeline (plan §15). Firmware
# toolchain (ESP-IDF v5.x) is a separate install -- see
# https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/get-started/
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Done. Activate with: source .venv/bin/activate"
echo "Next: scripts/download_track_a.sh to fetch the Kaggle casting dataset."
