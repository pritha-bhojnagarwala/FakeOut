#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=.venv-mac/bin/python
raw=data/ffpp_full_v1
prepared=data/spatial/full_local_v1
run=${1:?Provide a new output directory for the fresh run}
if [[ -e "$run" ]]; then
  echo "Choose a new run directory: $run" >&2
  exit 1
fi
mkdir -p "$run"
export PYTORCH_ENABLE_MPS_FALLBACK=0
"$python" -c 'import torch; assert torch.backends.mps.is_available(); print((torch.ones((2, 2), device="mps") ** 2).cpu())'
"$python" -u -m src.prepare_full_ffpp --root "$raw" --output "$prepared" --workers 3
"$python" - "$raw" "$prepared" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

from PIL import Image
from src.full_ffpp import digest, read_protocol
from src.spatial_data import validate_manifest

raw, prepared = map(Path, sys.argv[1:])
protocol = read_protocol(raw)
manifest = json.loads((prepared / 'manifest.json').read_text())
validate_manifest(manifest, require_holdout=True)
assert manifest['protocol_sha256'] == digest(raw / 'protocol.json')
expected = {video['video_id']: video for video in protocol['videos']}
assert len(expected) == len(manifest['videos']) == 10_000
keys = ('file', 'group_id', 'source_ids', 'split', 'label', 'compression', 'manipulation_type')
assert Counter(v['split'] for v in manifest['videos']) == {'train': 6000, 'val': 2000, 'test': 2000}
prior = set(protocol['previously_observed_source_ids'])
for video in manifest['videos']:
    locked = expected.pop(video['video_id'])
    assert all(video[key] == locked[key] for key in keys)
    assert video['label'] == int(video['manipulation_type'] != 'youtube')
    if video['split'] == 'test':
        assert prior.isdisjoint(video['source_ids'])
counts = Counter(sample['video_id'] for sample in manifest['samples'])
assert all(counts[v['video_id']] == v['selected_primary_crops'] for v in manifest['videos'])
assert len({s['crop_path'] for s in manifest['samples']}) == len(manifest['samples'])
for sample in manifest['samples']:
    path = (prepared / sample['crop_path']).resolve()
    assert path.is_relative_to(prepared.resolve()) and digest(path) == sample['crop_sha256']
    with Image.open(path) as crop:
        assert crop.size == (224, 224) and crop.mode == 'RGB'
        crop.verify()
print(f"Verified split, labels, and {len(manifest['samples']):,} crop files.", flush=True)
PY
"$python" -u mac/benchmark.py --data-root "$prepared" --device mps --batch-size 16 --steps 5
"$python" -u -m src.train_full_spatial --manifest "$prepared/manifest.json" \
  --protocol "$raw/protocol.json" --output "$run" --device mps --batch-size 16 --threads 4
