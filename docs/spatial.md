# Spatial baseline: training and inference

For the latest fresh final evaluation, see
[spatial_threshold_final_v1.md](spatial_threshold_final_v1.md). The first grouped
run is in [spatial_grouped_v1.md](spatial_grouped_v1.md). This page retains the initial
training-only pilot and explains the baseline interfaces.

## Implementation and current evidence

The spatial branch uses ImageNet-pretrained ResNet18 as a frozen 512-dimensional
image encoder, followed by a trainable linear binary head. Its 513 head parameters
are trained; the encoder and its BatchNorm statistics remain fixed. This is
transfer learning with cached CNN features, not end-to-end backbone fine-tuning.
It is a small, useful starting baseline for later comparison and fusion.

A CPU training-only pilot was completed using original FF++ video `585` and
Deepfakes video `585_599` at c23 compression. These belong to **one related source
group**, so both stay in training. No validation or test split is fabricated.

The pilot selected 12 primary-face crops per video at one-second intervals,
24 total, with labels authentic=0 and manipulated=1. The two videos each also
contained detected background faces. Dataset preparation retains those detections
but selects the largest valid face per sampled frame for training. This assumes
the main subject is the manipulation target. It was inspected for this pair;
additional multiple-face footage needs its own target/label review.

The run used seed 42, 60 epochs, batch size 16, AdamW learning rate 0.01,
weight decay 0.0001, and no augmentation. ImageNet RGB mean/std normalization is
applied once to the saved 224x224 crops. Training-only BCE decreased from
0.76204 after epoch 1 to 0.01149 after epoch 60. All 24 training crops were fitted
at threshold 0.5. **This is training-set fit, not measured detection accuracy on
unseen videos.** Validation/test metrics are explicitly unavailable.

The four-crop sanity subset reached BCE 0.02851 in 11 steps. Forward shapes,
finite gradients, optimizer updates, checkpoint reload, and video-level inference
were verified. The pilot's mean video scores were approximately 0.01064 for the
training original and 0.98784 for its training manipulation. These uncalibrated
scores do not establish generalization or calibrated confidence.

Pilot inference returns `prediction: inconclusive`, even when its debug threshold
label is authentic or manipulated. A model trained on one pair must not be
presented as a validated forensic detector.

## Prepare data

Keep datasets under ignored `data/`. The FF++ directory should contain paths such
as `original_sequences/youtube/c23/videos/585.mp4` and
`manipulated_sequences/Deepfakes/c23/videos/585_599.mp4`.

From the project root, activate the Python environment, then run:

```bash
python -m src.spatial_data --root data/ffpp --output data/spatial/pilot_primary --pilot
```

Use a new output directory: preparation and training refuse to overwrite an
existing experiment. The dataset manifest records video/crop hashes, source IDs,
labels, split groups, preprocessing paths, detection failures, source frame
indices, and estimated timestamps. Original video labels are not changed.

The retained user-supplied download script is
`scripts/faceforensics_download_v4.py`. Subject to dataset access and the dataset's
terms, an initial independent-data subset can be requested with:

```bash
python scripts/faceforensics_download_v4.py data/ffpp -d original -c c23 -t videos -n 40 --server EU2
python scripts/faceforensics_download_v4.py data/ffpp -d Deepfakes -c c23 -t videos -n 40 --server EU2
```

The script prompts for agreement to the dataset's terms. Do not bypass that
prompt or infer that a file is authentic simply from its contents. Preserve
labels and original/manipulated source relationships from the dataset.

During the initial pilot, the EU2 server `kaldir.vc.in.tum.de` returned `403 Domain
forbidden`. That environment-policy issue has since been resolved and the first
160-video grouped run is complete. A draft save alone does not apply future
network changes. Additional approved local videos can also be placed under
`data/ffpp` without using the server.

## Leakage-resistant training with additional groups

To prepare a proper held-out experiment, omit `--pilot`:

```bash
python -m src.spatial_data --root data/ffpp --output data/spatial/grouped_v1
python -m src.train_spatial --manifest data/spatial/grouped_v1/manifest.json --output runs/spatial_grouped_v1 --epochs 60
```

Preparation constructs connected components from all source IDs, including both
IDs in manipulated filenames. Entire components are assigned to seeded
approximately 60/20/20 train/validation/test splits. At least five independent
components and usable crops from both classes in each split are required. This
is an experimental grouped split, **not an official FF++ benchmark split**.
Source IDs, group IDs, identical video content, and identical crop content cannot
cross splits; conflicting labels on identical content are rejected.

Training fits only training crops, selects the checkpoint by validation BCE,
and evaluates the test crops after model selection. The threshold is fixed at
0.5, not selected on the test set. No calibration is claimed. Crop and video-level
accuracy, precision, recall, F1, confusion matrices and valid ROC-AUC are reported.
Videos with no usable crops are listed as unavailable and excluded from numeric
metrics. Review those exclusions, class balance, source groups, and crop quality
before treating any result as meaningful.

## Reproduce the training-only pilot

```bash
python -m src.train_spatial --manifest data/spatial/pilot_primary/manifest.json --output runs/spatial_pilot_new --pilot --epochs 60
```

The first pass computes frozen CNN features. Training then reuses those features,
which makes CPU head training inexpensive and avoids unnecessary repeated CNN
forward passes. Before training, a separate copy of the head must pass the
four-crop sanity check; it does not change the actual run's initialized head.

Default device selection prefers available Apple MPS, then available CUDA, then
CPU, and always prints the selected device. This session was verified on CPU,
not MPS. Use `--device mps` on the Mac to require MPS; unavailable requested devices
raise an error rather than silently falling back. Numerical behavior across
hardware is not assumed identical. `--threads 2` bounds CPU parallelism.

Run artifacts under ignored `runs/` include the full frozen encoder plus learned
head in `pilot.pt`/`best.pt`, optimizer state, run settings, input-manifest hash,
pretrained-weight hash, sanity-check results, training feature cache, loss history,
loss plot and a JSON report. Pilot runs keep the final configured epoch; they do
not call training loss validation loss. The full checkpoint reloads offline
without downloading pretrained weights. Checkpoints and videos are not in Git.

## Video inference

```bash
python -m src.predict_spatial --video /path/to/video.mp4 --checkpoint runs/spatial_pilot_new/pilot.pt --output runs/spatial_pilot_new/video_result.json
```

Inference applies the same primary-face crop policy and RGB normalization as
training. Its video score is the arithmetic mean of the primary-face sigmoid
scores over sampled frames. At least three usable frames are required by default.
No usable faces, insufficient frames, or a training-only pilot checkpoint yield
an inconclusive result rather than a fabricated confident prediction.

The structured JSON includes video metadata and hash, checkpoint version/hash,
score interpretation, threshold, sampled frames, boxes, detection scores, spatial
scores, warnings, and explicit unavailable states for unimplemented branches.
Suspicious samples are discrete sampled times; no temporal suspicious intervals
are invented. Detection indices are not facial track IDs. Multiple people,
identity switches, variable frame rate and sparse sampling remain limitations.

## Verification

```bash
python -m pytest -q
```

Tests cover crop safety, sampling, color handling, failed writes, no-face inputs,
source and duplicate-content leakage, label consistency, RGB normalization,
model/embedding shapes, frozen BatchNorm state, finite gradients, optimizer
updates, checkpoint reload, and honest pilot/empty-input outputs. Model tests do
not need network downloads.

A subsequent functional pass completed 15 checks against the two training
videos, the supplied two-speaker and face/hands clips, synthetic no-face and
one-frame clips, corrupt/missing files, invalid settings, and output overwrite
protection. All 28 automated tests also passed again. Results are recorded in
`spatial_functional_validation.json`; full per-frame outputs and score plots are
under ignored `runs/spatial_validation_v1/`.

The two demonstration clips had mean uncalibrated scores of approximately
0.55197 and 0.53178. Their manipulation labels are unverified, so no accuracy is
computed for them. All pilot outputs remain inconclusive. The two-speaker clip
had 30 detected face instances, but the spatial model scored only one primary
face per sampled frame, giving 15 frame scores. This distinction is important
until facial tracking and multiple-person aggregation are implemented.

## Remaining work after the first held-out baseline

- Expand beyond the first 40 source-pair groups and inspect labels and selected faces.
- Broaden the completed custom held-out experiment to additional data and official benchmark protocols.
- Extend the saved error analysis to compression/manipulation sensitivity.
- Compare against a simple baseline and consider limited backbone fine-tuning.
- Calibrate or clearly retain uncalibrated scores; validate the Mac runtime.

Temporal, frequency, motion, fusion, UI and reporting are separate later work.
