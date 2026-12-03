# Spatial baseline: first held-out FF++ run

This is the first 32-video test result. See
[spatial_threshold_final_v1.md](spatial_threshold_final_v1.md) for the subsequent
fresh 80-video comparison with thresholds selected before final evaluation.

## Result

A frozen ImageNet ResNet18 encoder and binary linear head were trained on a fresh
FaceForensics++ subset. The reserved test result is **26/32 videos correct
(81.25%)**, F1 **0.8125**, ROC-AUC **0.91797** at a fixed score threshold of 0.5.
There are three false positives and three false negatives. This is a small custom
Deepfakes/c23 experiment, not the official FF++ benchmark or a deployment claim.

| Split | Source-pair groups | Videos | Primary-face crops | Video accuracy | Video F1 | Video ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Training | 24 | 96 | 1,664 | 96.88% | 0.9697 | 0.9931 |
| Validation | 8 | 32 | 644 | 84.38% | 0.8485 | 0.9180 |
| Test | 8 | 32 | 554 | 81.25% | 0.8125 | 0.9180 |

Each split has equal authentic/manipulated video and crop counts. Test crop-level
accuracy is 79.06%; the main result above aggregates each video's sampled
primary-face scores by their arithmetic mean. Crops within a video are correlated
and are not counted as independent videos.

Source-group bootstrap intervals (2,000 resamples, seed 42) were 75.00–90.63% for
test accuracy and 0.8594–0.9766 for ROC-AUC. These are approximate intervals for
this small selected subset, not guarantees for arbitrary footage.

## Dataset and checks

- 40 new source pairs; 80 authentic and 80 Deepfakes videos, all c23 compression.
- Approximately 233 MiB downloaded; complete lengths and local SHA-256 recorded.
- Prior pilot/access-check sources 585, 599, 469 and 481 were excluded.
- Entire connected source-ID groups stay in one split; custom 60/20/20 assignment
  uses seed 42. This does not establish identity-disjointness across different IDs.
- All 2,862 sampled frames produced at least one usable face. No videos were
  excluded. Every selected PNG's checksum, readability and dimensions were checked.
- A representative crop from every video was visually reviewed. This is not
  exhaustive face-box ground-truth annotation.
- Largest-face selection assumes the manipulation target is the main subject;
  all detections are retained for audit, but background faces are not training
  examples or classified tracks.

Raw first-pass detection failed on the large frontal face in training source 748.
A detection-only input limit of 640 pixels recovered it. Bounding boxes and
landmarks are mapped back to the original image before cropping, retaining source
image detail. The same limit is stored in the checkpoint and used at inference.
The existing preprocessing CLI keeps its previous unscaled default; use
`--max-detection-size 640` to enable the training protocol explicitly.

With this resized protocol, the two-speaker regression clip still produced 30
correct detections across 15 sampled frames. The face/hands regression clip
produced eight facial detections, including partially covered/edge faces; the
hands-only samples remained empty. Coordinate conversion is regression-tested.

One training pair has a frame-rate discrepancy: originals 739 and 865 report 60
and 50 FPS, while Deepfakes 739_865 and 865_739 report 50 and 60. Frame counts and
image sizes match. Metadata is preserved and the discrepancy is logged in the
audit. FPS is not a spatial-model feature; estimated sampling timestamps should
not be treated as precise temporal alignment.

## Training protocol

- ImageNet ResNet18 frozen encoder, 512-dimensional embeddings; 513 trainable head
  parameters. Backbone weights and BatchNorm statistics remain fixed.
- RGB 224x224 crops, ImageNet normalization, no augmentation.
- AdamW, learning rate 0.001, weight decay 0.0001, batch size 16, seed 42.
- 60 epochs on CPU, two PyTorch threads; cached frozen features avoid repeated
  encoder work during head training.
- Forward pass, finite gradients, optimizer updates and tiny-subset overfitting
  passed before training. The four-crop sanity check reached BCE 0.02925 in 10
  steps.
- The checkpoint was selected at **epoch 33** using the lowest validation BCE
  (0.50405). Test crops were evaluated only after checkpoint selection. The test
  set was not used to tune hyperparameters or threshold.
- Checkpoint reload and direct video inference were verified against saved
  crop-based scores. A real no-face video fixture remained inconclusive with no
  invented score. All **32 automated tests passed**.

## Reproduce

From the project root with the project's Python environment activated:

```bash
python -m src.download_ffpp_subset --output data/ffpp_grouped_v1/raw --pairs 40 --workers 3
python -m src.spatial_data --root data/ffpp_grouped_v1/raw --output data/spatial/grouped_scaled_v1 --seed 42 --max-detection-size 640
python -m src.train_spatial --manifest data/spatial/grouped_scaled_v1/manifest.json --output runs/spatial_grouped_v1 --epochs 60 --learning-rate 0.001 --batch-size 16 --threads 2
python -m src.predict_spatial --video /path/to/video.mp4 --checkpoint runs/spatial_grouped_v1/best.pt --output runs/spatial_grouped_v1/new_video.json
```

Dataset access and the dataset's terms remain prerequisites. Choose fresh output
directories when repeating commands; existing experiment outputs are preserved.
The selection, preprocessing manifests, download hashes and audit are under
ignored `data/`. Trained weights and full reports are under ignored `runs/`.

## Artifacts and remaining limitations

- `runs/spatial_grouped_v1/best.pt`: selected full encoder/head checkpoint.
- `report.json`, `heldout_summary.json`, `history.json`, `verification.json`:
  metrics, settings, source hashes, checkpoint checks and error records.
- `training_selection.png`, `heldout_metrics.png`, `test_errors.jpg`: learning
  curves, test confusion matrix/ROC, and representative crops from all six errors.
- `docs/spatial_grouped_v1_protocol.json` and `spatial_grouped_v1_results.json`:
  lightweight experiment records suitable for code review without the dataset.

The gap between training and held-out performance remains substantial. Only one
manipulation method and compression setting were evaluated; cross-dataset
performance, other manipulation methods, calibration, backbone fine-tuning and
Mac MPS execution remain unverified. Scores are uncalibrated and automated results
are not definitive authentication. Tracking and all-face video aggregation are
not implemented. No further test-driven retuning was performed after this run.
