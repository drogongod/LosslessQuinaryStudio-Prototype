#!/bin/sh
# Linux: builds the engine and sets everything up inside this folder. Needs gcc, python3 (3.10+), python3-venv, and python3-tk for the window.
set -e
cd "$(dirname "$0")"
sh egypt/build.sh
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
.venv/bin/python tests/test_quick.py
echo 'Done. Start the window with: .venv/bin/python studio.py'
