# Validation thresholds and fresh final evaluation

This experiment chooses operating thresholds on the existing validation videos,
locks both model checkpoints and thresholds, then evaluates the previously
reserved source groups. There is no training or final-test-driven retuning.

## Locked selection

The rule is maximum validation **video accuracy**, breaking ties by fewer false
positives, then closeness to 0.5. Candidate thresholds are midpoints between unique
validation video scores plus 0, 0.5 and 1. Scores remain uncalibrated; choosing a
threshold does not turn them into calibrated manipulation probabilities.

| Model | Threshold | Validation accuracy | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: |
| Frozen ResNet18 baseline | 0.3940696998 | 87.5% (28/32) | 4 | 0 |
| Layer4 fine-tuned | 0.4730317161 | 87.5% (28/32) | 1 | 3 |

Before downloading the fresh images, the fine-tuned model was selected as the
preferred candidate because it made fewer validation false positives at equal
accuracy. If accuracy and false positives had tied, higher validation ROC-AUC,
then the simpler frozen baseline, would break the model tie. This preference is
not changed after seeing final results.

Separate inference checkpoints preserve all original weight tensors exactly;
only the decision threshold and selection metadata change. Optimizer state is
omitted from these inference copies. Original training checkpoints are retained.

`runs/spatial_threshold_final_v1/locked_selection.json` and its SHA-256 file record
validation scores, checkpoint hashes, thresholds, the preferred model and the
reserved source pairs. The complete threshold grid is retained separately.

## Fresh set and protocol

The reservation contains 20 source pairs, giving 40 authentic and 40 Deepfakes
videos at c23. Every prior source ID, including the original pilot and access
checks, is excluded. Source separation is not a claim of verified identity
separation across different IDs.

All 80 files downloaded. One initial HTTP 503 was recovered with a sequential
retry after a successful HEAD response. The original failure report and recovered
download report are both retained. Byte counts and recorded checksums match.

Preparation yielded 1,620 usable primary-face crops (810 per class). All 80 videos
have at least three valid sampled frames. Source IDs, video hashes and crop hashes
do not overlap prior data. The fixed preprocessing is one-second sampling,
YuNet detection threshold 0.85, detection input limit 640, original-resolution
cropping and ImageNet normalization. Representative crops from every video were
reviewed without model scores. No images or settings were changed based on final
predictions.

The prepared manifest is explicitly evaluation-only and training validation
rejects it. Both models see identical crops. They share an unchanged frozen
prefix; final evaluation caches that prefix once and checks equality before
using it for the two separately fixed last blocks/heads. Videos with fewer than
three usable crops would remain inconclusive and be reported in coverage, rather
than receiving fabricated predictions.

The main outcome is video-level mean-score classification. Crop metrics inherit
video labels and are not independently annotated frame-level manipulation truth.
Fixed-0.5 reference metrics are also reported from the same scores, as declared
before evaluation. Source-group bootstrap intervals use 2,000 paired resamples.

## Reproduce

```bash
python -m src.threshold_spatial select --baseline-run runs/spatial_grouped_v1 --finetuned-run runs/spatial_finetune_layer4_v1 --reservation data/ffpp_final_holdout_reservation.json --output runs/spatial_threshold_final_v1
python -m src.download_ffpp_subset --reservation data/ffpp_final_holdout_reservation.json --output data/ffpp_final_v1/raw --workers 3
python -m src.spatial_data --root data/ffpp_final_v1/raw --output data/spatial/final_v1 --evaluation-only --max-detection-size 640
python -m src.threshold_spatial evaluate --selection runs/spatial_threshold_final_v1/locked_selection.json --manifest data/spatial/final_v1/manifest.json --prior-manifest data/spatial/grouped_scaled_v1/manifest.json
```

Use new experiment directories for independent reproductions. Existing locks,
checkpoints and final results are protected from overwrites. Dataset access and
its terms remain prerequisites. Data, crops and model weights stay outside Git.

## Completed fresh results

All 80 videos were classified, with no missing-evidence exclusions. These are
video-level metrics on exactly the same fresh cohort:

| Model | Accuracy at fixed 0.5 | Accuracy at validation-selected threshold | Tuned F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Frozen baseline | 75.00% (60/80) | 72.50% (58/80) | 0.7500 | 0.8238 |
| Layer4 fine-tuned | 81.25% (65/80) | 81.25% (65/80) | 0.8052 | 0.8825 |

The preselected fine-tuned model has 34 true authentic predictions, 31 true
manipulated predictions, 6 false positives and 9 false negatives. Its locked
threshold is 0.4730317161. The tuned frozen model has 25 true authentic predictions,
33 true manipulated predictions, 15 false positives and 7 false negatives.

Threshold optimization improved the apparent validation accuracy but did not
improve fresh accuracy. It worsened frozen accuracy and left fine-tuned accuracy
unchanged. No threshold was revised after observing this result. At the common
fixed 0.5 reference threshold, fine-tuning has a 6.25 percentage-point higher
accuracy point estimate than the frozen baseline; this isolates the model change
more fairly than comparing its new score with the earlier 32-video test cohort.

Approximate source-group bootstrap 95% accuracy intervals were 66.25–78.75% for
the tuned frozen model and 75.00–87.50% for the tuned fine-tuned model. The paired
accuracy-difference interval at the common 0.5 threshold was 0.00–12.50 percentage
points. The point-estimate gain should not be interpreted as a guaranteed gain
on arbitrary footage.

All 37 automated tests pass. Full-video inference for two prechosen fresh videos
per model reproduces the saved mean scores and locked-threshold labels. No-face
fixtures remain inconclusive. Checkpoint and selection hashes are unchanged.

Artifacts under ignored `runs/spatial_threshold_final_v1/` include:

- `layer4_finetuned_thresholded.pt`: validation-preselected inference checkpoint.
- `frozen_baseline_thresholded.pt`: fixed comparison model with its selected threshold.
- `final_evaluation.json`, `comparison_analysis.json`, `functional_verification.json`.
- `fresh_final_metrics.png`/`.pdf`: confusion matrices and paired ROC curves.

A compact review record is in `docs/spatial_threshold_final_v1_results.json`.
To use the preselected checkpoint:

```bash
python -m src.predict_spatial --video /path/to/video.mp4 --checkpoint runs/spatial_threshold_final_v1/layer4_finetuned_thresholded.pt --output runs/spatial_threshold_final_v1/new_video.json
```

The inference JSON includes the threshold's validation-only selection provenance.
The fresh set is now observed: do not repeatedly retune against these results.
This remains a custom, single-manipulation/single-compression FF++ evaluation,
not the official benchmark or evidence of universal detection performance.
