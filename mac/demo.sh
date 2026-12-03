#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv-mac/bin/python app/server.py --checkpoint runs/spatial_full_local_fresh_v1/selected.pt --temporal-run runs/temporal_gru_v1 \
  --frequency-report runs/frequency_fft_v1/report.json \
  --motion-model runs/motion_upgrade_hybrid_v1/model.json \
  --lip-audio-model runs/lip_audio_heads_v1/model.json \
  --fusion-model runs/fusion_v1/model.json \
  --improvement-model runs/experiments_v5/model.json
