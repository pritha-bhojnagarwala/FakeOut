# FakeOut research inference models v1

Inference-only model bundle for the retained `experiments_v5` local demo.
It contains trained classifiers, pretrained encoders, calibration settings and
metadata needed by the four branches and learned fusion. No dataset videos,
user uploads, crop caches or optimizer state are intentionally distributed.

Install from the corresponding source checkout:

```bash
.venv-mac/bin/python tools/setup_models.py
bash mac/demo.sh
```

The installer verifies the archive, its manifest, individual files and source
bindings. SHA-256 and sizes are pinned in `models/release.json`. Use only the
matching source version; integrity checks are retained rather than bypassed.

The export changes machine-specific metadata paths to project-relative paths
and updates dependent integrity bindings. Learned tensors, fitted estimators,
thresholds and calibration coefficients are unchanged. This is packaging of
the existing model, not another training experiment or an accuracy upgrade.

Research/private-study use only. The archive includes the upstream LRW mouth
encoder license in `models/RELEASE_NOTICES.txt`; source provenance and notices
are also in the repository. Dataset rights remain with their owners. Read the
README's known limitations before interpreting scores.
