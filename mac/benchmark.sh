#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv-mac/bin/python mac/benchmark.py --device mps --batch-size 16 --steps 5 "$@"
