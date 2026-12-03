# Motion fallback and matched-encoder GRU

This experiment uses the existing datasets. It does not replace the demo models
or train fusion. Outputs are isolated in `runs/recovery_v3`.

## Motion routing

Use the original hybrid motion model whenever it produces a finite score. Use
the robustness-v2 motion model only when the original is unavailable. Routing
does not inspect the label, dataset, confidence or disagreement. Each route uses
its own threshold; raw scores from the two models are not averaged.

Two policies were fixed before replaying the existing tests:

1. Preserve each model's original threshold and all available original decisions.
2. Calibrate each route on its validation cohort, targeting at most 10% genuine
   false positives per represented validation domain. Small fallback cohorts
   make that estimate uncertain; the budget is not an external-data guarantee.

Completed diagnostic results:

| Dataset | Coverage | Original thresholds: balanced accuracy / fake recall / genuine FPR | Validation-calibrated: balanced accuracy / fake recall / genuine FPR |
| --- | --- | --- | --- |
| FF++ | 2,000/2,000 | 86.78% / 93.81% / 20.25% | 87.84% / 82.69% / 7.00% |
| Celeb-DF | 100/100 | 52.21% / 4.41% / 0.00% | 50.74% / 1.47% / 0.00% |
| DFD | 3,403/3,424 | 55.53% / 19.49% / 8.43% | 52.81% / 12.08% / 6.46% |

The fallback improves availability, but does not solve transfer. Calibration
reduces false alarms at the cost of missing more manipulated videos. Combined
ROC-AUC is deliberately omitted because the routes' raw scores are not on a
shared calibrated scale. Reports also expose unavailable videos and the fraction
of all fake inputs detected, rather than crediting abstentions as correct.

## New temporal heads

The fixed encoder is the validation-selected matched-pair ResNet18 checkpoint at
`runs/robust_v2/spatial/matched_pairs/selected.pt`. Both GRUs start with fresh
weights and optimizers; the original GRU is not reused with changed features.
The encoder stays frozen during GRU training.

Train/validation retain the existing source-group protocol: 8,543 training videos
and 3,183 validation videos across FF++, Celeb-DF and genuine LAV-DF footage.
No test video enters feature fitting, epoch selection or threshold calibration.

Two predeclared sampling schedules are compared:

- One sample per second, using the existing verified face crops.
- Four samples per second within up to three uniformly placed short bursts per
  video. Each burst contains at most eight consecutive samples. Tracks reset
  between bursts and gaps split windows. Clips below 4 FPS are unavailable for
  this candidate; missing observations are not invented.

Both use eight-sample windows, at least three real observations, a 64-unit GRU,
512-dimensional encoder features, weighted binary loss, AdamW at 0.001 and at
most 12 epochs with patience three. Class/domain/method/video balancing prevents
long clips from dominating. Validation loss, including neutral penalties for
unavailable videos, chooses epochs and the sampling schedule. One global
validation-selected threshold is used per candidate. Final calibration and GRU
inference use CPU; encoder feature extraction uses MPS.

Encoder, feature configuration, source files and checkpoint hashes bind each
candidate to its matching runtime. The dense candidate cannot be dropped into
the demo's one-second sampling path unchanged.

## Progress and checks

`pipeline_status.json` records the active stage; `feature_status.json` records
feature progress. `progress.log` contains ongoing output. The background
coordinator proceeds through feature extraction, both training jobs, locked
diagnostic replays and `summary/results.txt` without requiring an open Terminal.
Stages retain completed per-video records for restart.

Checks include routing decision preservation, unavailable-score handling, burst
boundaries, native MPS forward/backward execution, crop/frame correspondence and
encoder agreement between saved crops and fresh decoding. Before replay, the
runtime must agree with cached validation features. Replays compare both fresh
GRUs with the existing temporal baselines and report coverage, false positives,
fake recall, balanced accuracy and paired source-group uncertainty.

FF++, Celeb-DF and DFD test results have already been examined during development.
These repeated evaluations are diagnostics, not fresh independent confirmation.
Check `pipeline_status.json` and candidate reports for actual completion; this
document does not assert that the new GRUs have improved performance.
