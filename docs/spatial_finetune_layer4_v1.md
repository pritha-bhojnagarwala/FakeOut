# Last-block fine-tuning experiment

This experiment compares against the frozen baseline using **validation data
only**. The earlier test set has already been examined and is deliberately not
scored again for model selection. Fresh final evaluation was completed in the
subsequent [threshold-selection stage](spatial_threshold_final_v1.md); this page
retains the validation-only fine-tuning results.

## Fixed controls

- Same `grouped_scaled_v1` dataset manifest and source groups.
- Same RGB normalization, 224x224 crops, YuNet threshold 0.85, input limit 640.
- Same largest-face selection, no augmentation, batch size 16, seed 42.
- Parent: `runs/spatial_grouped_v1/best.pt`, selected at baseline epoch 33.
- Frozen baseline validation: BCE 0.50405, video accuracy 84.375%, F1 0.8485,
  ROC-AUC 0.91797 across 32 validation videos.

## Change being tested

Only ResNet18 layer4 and the classification head are trainable. Stem/layer1/
layer2/layer3 weights stay fixed. All BatchNorm running statistics remain fixed;
layer4's trainable affine parameters can adapt. There are 8,394,241 trainable
parameters, compared with 513 in the frozen baseline.

Frozen-prefix outputs are cached before training. Layer4 and the head are then
recomputed with gradients for each minibatch. Caching the frozen prefix is
mathematically equivalent to recomputing it here because its weights, running
statistics, inputs and normalization are fixed and augmentation is disabled.

AdamW uses encoder learning rate 1e-5, head learning rate 1e-4, weight decay 1e-4.
The maximum is 10 epochs, with early stopping after three epochs without a
validation-BCE improvement. The unchanged baseline at fine-tuning epoch 0 is
included in checkpoint selection so a worse candidate does not replace it.

Before the full run, a separate four-crop probe checked finite gradients, actual
layer4 updates, unchanged prefix weights and unchanged BatchNorm buffers. The
probe uses diagnostic learning rates and is discarded; actual training starts
from the unchanged parent checkpoint.

## Commands and artifacts

```bash
python -m src.finetune_spatial --manifest data/spatial/grouped_scaled_v1/manifest.json --parent-checkpoint runs/spatial_grouped_v1/best.pt --output runs/spatial_finetune_layer4_v1 --epochs 10 --patience 3 --encoder-lr 0.00001 --head-lr 0.0001 --batch-size 16 --threads 2
```

Choose a fresh output directory for another experiment. `prefix_cache.pt`,
`best.pt`, `history.json`, `sanity_checks.json`, the final `report.json` and
`validation_curve.png` are stored under ignored `runs/`. Old checkpoints remain
unchanged. Fine-tuned checkpoints load through the existing spatial inference
command; both old and new architectures remain supported.

## Completed result

Early stopping ended the run after five epochs. Epoch 2 was selected by the
predeclared validation-BCE rule. All metrics below concern the same 32 validation
videos (644 crops), not a new test set.

| Metric | Frozen baseline | Selected last-block checkpoint |
| --- | ---: | ---: |
| Validation video accuracy | 84.375% | 84.375% |
| Video precision | 0.8235 | 0.9231 |
| Video recall | 0.8750 | 0.7500 |
| Video F1 | 0.8485 | 0.8276 |
| Video ROC-AUC | 0.9180 | 0.9453 |
| Crop-level BCE | 0.50405 | 0.40002 |
| False positives / false negatives | 3 / 2 | 1 / 4 |

The selected checkpoint improved validation loss and ranking, but it did not
improve video accuracy and its F1 decreased. It exchanges fewer false accusations
for more missed manipulations at the unchanged 0.5 threshold. The frozen baseline
remains the accuracy reference; no automatic replacement was made.

Epoch 4 briefly reached 87.5% validation accuracy but had higher BCE (0.42901)
than epoch 2. It was not selected or promoted by changing the rule after seeing
the results. Training video accuracy reached 100% in the selected model, while
validation stayed lower, consistent with substantial overfitting risk.

All 34 tests passed. Full-image validation inference reproduced cached-prefix
scores; no-face handling remained inconclusive. The selected checkpoint's frozen
prefix and all BatchNorm running buffers exactly match the parent. The isolated
four-crop sanity fit passed in three steps.

The earlier test split was not rescored. Twenty new source pairs (80 videos)
were reserved in `data/ffpp_final_holdout_reservation.json`, excluding all prior
sources. Only source metadata was reserved at this stage; those images were not
downloaded, inspected, trained on or scored during fine-tuning. They were later
evaluated with locked models and thresholds in `spatial_threshold_final_v1`.

Artifacts: `runs/spatial_finetune_layer4_v1/best.pt`, `report.json`,
`functional_verification.json`, `history.json` and `validation_curve.png`.
A compact review record is in `spatial_finetune_layer4_v1_results.json`.

Validation improvements are not evidence of improved held-out test accuracy.
Scores remain uncalibrated.
