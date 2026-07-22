#!/usr/bin/env bash
# One-time setup for macOS / Linux. Creates a venv and installs dependencies.
# Usage:  bash setup.sh
set -e

PY="${PYTHON:-python3}"
echo "Using Python: $($PY --version)"

$PY -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

echo
echo "Done. To use it:"
echo "  source .venv/bin/activate"
echo "  python -m depth3d.web        # web UI  -> http://localhost:8000"
echo "  python -m depth3d.cli in.mp4 out_3d.mp4   # or CLI"
