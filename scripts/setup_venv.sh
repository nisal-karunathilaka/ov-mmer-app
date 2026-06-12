#!/usr/bin/env bash
# Create OV-MMER-APP/.venv and install dependencies.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "ERROR: $PYTHON not found. Set PYTHON=python3.11 (or similar) and retry." >&2
  exit 1
fi

if [[ ! -d .venv ]]; then
  echo "Creating virtual environment at $ROOT/.venv"
  "$PYTHON" -m venv .venv
fi

PY="$ROOT/.venv/bin/python"
PIP="$ROOT/.venv/bin/pip"

"$PIP" install --upgrade pip
"$PIP" install -r requirements-build.txt

echo ""
echo "Setup complete."
echo "  Place checkpoints in models/ (see models/README.md)"
echo "  Start demo:        ./run app"
echo "  Full 10k build:  ./run catalog-10k --sync-catalog && ./run download --workers 4 && ./run index --skip-indexed"
