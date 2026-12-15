#!/bin/sh
# Opens lora-captioner. On macOS double-click start.command; on Linux run ./start.sh (not tested yet).
# The first time, it sets up a Python environment in .venv (about a minute).
cd "$(dirname "$0")" || exit 1

PYTHON=""
for candidate in python3 python3.14 python3.13 python3.12 python3.11 python; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
    PYTHON="$candidate"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "lora-captioner needs Python 3.11 or newer: https://www.python.org/downloads/"
  exit 1
fi

if [ ! -x .venv/bin/python ] || ! cmp -s requirements.txt .venv/requirements.txt; then
  echo "Setting up lora-captioner (first time only)..."
  if [ ! -x .venv/bin/python ]; then
    "$PYTHON" -m venv .venv || exit 1
  fi
  .venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt || exit 1
  cp requirements.txt .venv/requirements.txt
fi

exec .venv/bin/python app.py "$@"
