# Full core FaceForensics++ spatial run

Status: download and preprocessing started, training queued. No new accuracy
result is available yet. The earlier 81.25% result belongs to the small
Deepfakes-only experiment and is not a result for this run.

## Scope authorized by the user

All 1,000 core original videos and all 1,000 videos from each of Deepfakes,
Face2Face, FaceSwap, and NeuralTextures, at both c23 and c40: 10,000 files.
Raw/uncompressed, FaceShifter, and DeepFakeDetection extensions are excluded.
The user explicitly selected this scope. Raw copies exceed local storage.

## Leakage controls

The source-pair inventory and split were locked before the full download.
There are 500 pairs: 300 training, 100 validation, 100 final test. Every method,
direction, and compression of a pair shares its split. All 124 previously
observed source IDs are excluded from the new final test. Earlier experiments'
test sets remain historical; their results are never presented as fresh here.
This is a custom source split, not the official FF++ benchmark split. Identity
separation across different source videos has not been established.

Protocol: `data/ffpp_full_v1/protocol.json` and its SHA256 sidecar.
Every downloaded video is recorded by size and SHA256. Earlier local videos
are reused by hard link where the official relative path matches. Neither
earlier videos nor experiments are overwritten. Failed or incomplete transfers
are retried by the supervisor; training requires the entire inventory.

## Model and selection

Start ResNet18 from verified ImageNet weights, rather than continuing a model
that has previously seen FF++ validation/test data. Train layer4 and the binary
head; keep the earlier encoder and all BatchNorm running statistics frozen.
Use one head warmup epoch, then encoder LR 3e-5/head LR 3e-4 with cosine decay,
AdamW weight decay 1e-4, gradient clipping 5, batch32, seed2026, at most 12 epochs,
and patience3. This is a larger spatial experiment, not the final four-branch
system and not a guarantee of better held-out performance.

YuNet samples at one-second intervals, threshold .85, max detection side640,
and chooses the largest valid face. Every training video with usable crops
contributes each epoch, capped at eight random frames per video to limit
correlation and CPU cost. Half the loss weight belongs to real videos; each
fake method gets one eighth. Videos receive equal mass within a category,
regardless of length. Training augmentation: flip, mild color jitter, optional
JPEG quality55–95, applied identically to real and fake categories.

Select the checkpoint with lowest category-balanced validation video BCE,
using eight evenly spaced validation frames per video. After checkpoint
selection, use all validation crops for threshold selection. Maximize the
minimum recall across real specificity and the four fake-method recalls;
break ties by balanced accuracy, real specificity, proximity to .5, then lower
threshold. Save the selected checkpoint and threshold lock before constructing
the final-test image loader. At least three faces are required for a video
decision; report unavailable videos and coverage instead of silently labeling
them. Scores remain uncalibrated.

Final evaluation reports overall and balanced accuracy, false-positive and
false-negative rates, F1, ROC-AUC, confusion matrices, per-method and
per-compression results, plus individual errors. The predeclared .5 threshold
is reported alongside the selected threshold. The final test must not be used
to choose a different model or threshold after inspection.

## Execution and progress

The CPU-only environment has a quota of four CPU cores, no CUDA or MPS, and
approximately 58 GB free at launch. Full preprocessing and training can take
many hours. The supervisor is an actual local process; it can continue while
the environment remains running, but is not a hosted job service and cannot
survive environment shutdown automatically. Data preparation and completed
training epochs support explicit resume. Selection/evaluation failures after
the final lock require review to avoid repeated final-test evaluation.

Progress files:

- `data/ffpp_full_v1/download_status.json`
- `data/spatial/full_v1/status.json`
- `data/ffpp_full_v1/pipeline_status.json`
- `runs/spatial_full_v1/status.json` once training starts

Logs: initial processes in `/workspace/.setup/fakeout/full_ffpp_*_v1.log`;
supervisor resume/training logs in `data/ffpp_full_v1/logs/`.

Resume with no duplicate running supervisor/download/preparation process:

```bash
/workspace/.venvs/fakeout/bin/python -u -m src.run_full_ffpp \
  --root data/ffpp_full_v1 --prepared data/spatial/full_v1 \
  --run runs/spatial_full_v1
```

No files from this work have been committed or pushed. No near-zero error
claim will be made without held-out evidence; unseen generators, identities,
compression artifacts, and ordinary real videos remain separate challenges.

## Automatic recovery and decoding optimization

The user authorized handling errors without further permission. The supervisor
retries preprocessing and pre-selection training failures up to three times;
training resumes from the last complete epoch. It preserves the selection lock
if a failure occurs during final evaluation, so it cannot silently repeat final
testing or tune against that test. Unrecoverable failures are recorded in
`pipeline_status.json`; an ordinary local script cannot diagnose arbitrary
new code bugs without an active coding session.

Sequential decoding now uses OpenCV grab on every source frame and retrieve
only on sampled frames. This avoids BGR conversion for discarded frames without
seeking or changing sample indices. On original000, sampled pixel hashes were
identical for both c23 and c40; isolated decoding speedups were 1.86x and 1.89x.
This is not a claim that the entire preprocessing stage is twice as fast:
YuNet inference and PNG writing are unchanged. The original preprocessing batch
finished before the optimized workers resumed, preserving completed results.
The data protocol, sampling interval, model settings, and splits are unchanged.
The optimization benchmark is in
`data/ffpp_full_v1/verification/decoder_benchmark.json`.

Before optimization, 744 videos took about 35 minutes, projecting roughly seven
more hours for preprocessing alone, plus training. Completion within a few
hours cannot be guaranteed on this CPU-only instance. No data or scientific
checks were removed to promise a deadline.
