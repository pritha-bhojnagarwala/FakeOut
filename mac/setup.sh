#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo 'Run this on your Apple Silicon Mac, using a native arm64 Terminal.' >&2
  exit 1
fi
if [[ -x .venv-mac/bin/python ]]; then
  fakeout_python=.venv-mac/bin/python
elif command -v python3.12 >/dev/null 2>&1; then
  fakeout_python=python3.12
elif command -v python3.11 >/dev/null 2>&1; then
  fakeout_python=python3.11
elif command -v python3 >/dev/null 2>&1; then
  fakeout_python=python3
else
  echo 'Install Python 3.12 for macOS from https://www.python.org/downloads/macos/ first.' >&2
  exit 1
fi
"$fakeout_python" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,14), "Use Python 3.11, 3.12, 3.13, or 3.14"'
if [[ ! -x .venv-mac/bin/python ]]; then
  "$fakeout_python" -m venv .venv-mac
fi
.venv-mac/bin/python -m pip install --upgrade pip
.venv-mac/bin/python -m pip install -r mac/requirements-mac.txt
.venv-mac/bin/python -c 'import torch; assert torch.backends.mps.is_available(), "PyTorch MPS is unavailable; verify native arm64 Python and macOS"; print("Apple GPU / MPS available")'
echo 'Setup verified.'
