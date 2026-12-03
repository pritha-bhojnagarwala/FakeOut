# Robustness experiments: steps 1–4

## Completed outcome

All stages completed, including 100 Celeb-DF, 3,424 distinct DFD and 2,000 FF++
diagnostic inputs: 5,524 evaluations with zero processing failures. Model weights,
runtime sources and thresholds still match the seal written before the replays.
No demo model replacement or branch fusion was performed.

Balanced accuracy of the validation-selected candidates:

| Candidate | FF++ | Celeb-DF source replay | DFD |
|---|---:|---:|---:|
| Spatial, matched pairs | 83.78% | 95.50% | 71.51% |
| Frequency, local windows | 61.62% | 75.74% | 56.27% |
| Motion, available heads without head–face | 66.66% | 67.46% | 53.41% |

Motion coverage on DFD increased from 2,141/3,424 (62.53%) to 3,369/3,424
(98.39%). This succeeded as a coverage intervention but did not establish a
detection improvement. On the 2,107 inputs shared by old and new motion coverage,
the original model has 57.07% balanced accuracy, transfer-v1 has 54.30%, and the
new model has 53.69%. Covered-only comparisons are therefore not explained
solely by adding harder cases. `summary/common_coverage_motion.json` records
the paired coverage comparison and its exact fixed cutoffs.

The blended spatial variant reached 74.16% DFD balanced accuracy, versus 80.28%
on FF++ and 91.08% on Celeb-DF. It was not validation-selected; its DFD result
cannot be used retrospectively to select it as the experiment's winner. Matched
pairs without blends were selected at epoch 1. The blend run also selected epoch
1. Frequency selected logistic regression with mean window pooling. The motion
subset was selected by the predeclared validation loss with an abstention penalty,
not by the largest validation balanced accuracy alone.

Frequency and motion remain unsuitable as replacements based on these results.
The temporal branch was not retrained with the new spatial encoder, so the new
encoder must not be substituted into the existing encoder-pinned GRU pipeline.
All replay sets had previously been examined; none provides new independent
confirmation for changes motivated by their earlier results.

Full tables and individual motion-head results are in
`runs/robust_v2/summary/results.txt`.

The authorized experiment implements motion coverage improvements, source-related
real/fake training, synthetic face blending, and local frequency/motion subset
comparisons. It does not train cross-branch fusion or replace the demo's models.
The coordinator writes actual completion/failure state to
`runs/robust_v2/pipeline_status.json`; starting the jobs is not a completed result.

## Data and evaluation policy

The exact train/validation inventory from `runs/transfer_v1/manifest.json` is
preserved: 8,543 train and 3,183 validation videos, with original FF++ and Celeb-DF
source groups unchanged. All 11,726 videos receive the new motion/frequency
measurements for a consistent diagnostic inventory. LAV-DF genuine training
crops supply synthetic spatial pairs; motion and frequency fitting use the
two domains with both natural classes, FF++ and Celeb-DF. LAV-DF dev remains a
genuine validation stress check. No previously tested video enters fitting.

Candidate family, subset, pooling and cutoff selection use validation only.
Each candidate uses one global cutoff chosen for at most 10% genuine false
positives in each represented validation domain. Coverage and fake recall are
reported alongside FPR. Missing predictions are never counted as correct, and
selection loss assigns unavailable cases the neutral binary loss `log(2)`.

The previous Celeb-DF 100-video source holdout, 3,424 distinct DFD inputs and
2,000 FF++ final inputs are replayed only after a global model/source/threshold
seal. **All these datasets were already examined and informed the motivation
for this work. Replays are diagnostic, not new independent confirmation.** A
new untouched dataset is still needed for a clean final claim. People can recur
across source groups. No test-driven retraining or cutoff adjustment is scheduled.

## Motion coverage and partial evidence

The separate `robust_motion_extract.py` leaves every existing extractor/runtime
unchanged. It adds:

- Up to three full-frame landmark detections at a maximum 960-pixel image side.
  Periodic YuNet proposals support ROI landmark recovery between proposal updates.
  Minimum face/eye sizes are measured in the working frame, not in enlarged ROI pixels.
- Conservative timestamp-based track matching across gaps up to 0.24 seconds.
  Ambiguous associations start new tracks. Tracking is geometric, not identity recognition.
- Overlapping 2.4-second windows, stride 1.2 seconds, minimum measured span 1.2
  seconds and 15 actual samples. Long gaps split sequences; missing source frames
  are not invented. Temporal sequence features interpolate only within accepted windows.
- Separate eye checks: unreliable eyes can make blinking/gaze unavailable without
  discarding usable mouth or face measurements. Blur, visibility, small-face,
  eye, window, ROI and native mouth-rate diagnostics are retained.
- The mouth encoder still requires 29 genuine sampled frames and at least 23 Hz
  effective rate. Low-FPS clips cannot acquire new physical evidence by interpolation.
  Up to three eligible excerpts per track use the unchanged frozen LRW encoder.

Fake training windows use the dominant track because video labels do not identify
which person is manipulated. Genuine training can use all tracks. At inference,
each named head takes the maximum of its per-track window means. This allows
non-primary people to contribute, but clip labels do not validate per-person
attribution, and more tracks can increase false alarms. Validation uses the same policy.

Heads retain the prior small model families; the learned-mouth classifier uses
a fixed small boosted-tree family. Three source-group folds generate out-of-fold
training predictions for the within-motion aggregate. Small boosted aggregates
can handle absent heads; label-independent head dropout at 20% and 50% trains
that fallback. Every row retains at least some measured evidence. All-missing
inputs remain unavailable.

Validation comparisons include all heads, each head removed, a predefined compact
set (blinking, lips, gaze, smoothness and learned mouth), and learned mouth alone.
All/compact variants requiring every included head are comparators. The default
is selected from available-evidence variants only. All named heads and all fitted
aggregate alternatives are preserved; test results do not decide head removal.
These are learned associations with clip labels, not proof of abnormal physiology.

## Matched pairs and synthetic blends

Natural training pairs share the split, domain, compression setting and at least
one supplied original-source identifier. Crop timestamps must be within 0.55 seconds.
Both possible Celeb-DF originals are treated conservatively as related sources;
the pairing does not claim verified donor/target mapping or pixel alignment.
`pairing_audit.json` records unmatched samples. Each eligible fake video contributes
up to four pairs per epoch.

Two controlled candidates start from the same transfer-v1 spatial checkpoint with
fresh optimizers: matched pairs alone and matched pairs plus blends. No optimizer
state is imported from an earlier experiment. Layer4/head learning rates are
0.000002/0.00002, with up to six epochs and patience two. Each batch contains eight
real/fake pairs. Binary classification loss is supplemented by a 0.1-weight pair
ranking loss with margin 0.5. Earlier layers and batch-normalization running
statistics remain frozen.

Blends use genuine training crops only: a mildly warped, color/blur-perturbed copy
is softly blended into the original within a variable facial ellipse. Up to two
genuine crops per video contribute per epoch. Both pair members then receive the
same flip, brightness, resize, blur and JPEG settings. Family/domain/method/video
weighting prevents repeated windows or long videos dominating training.

This is an explicitly documented **SBI-inspired variant**, not a reproduction of
the published landmark-mask method. [Self-Blended Images](https://arxiv.org/abs/2204.08376)
motivates the experiment; its published gains do not predict this implementation's
results. Validation compares the two candidates rather than assuming blending helps.

The new spatial encoders are not fed into the existing GRU: its encoder hash is
pinned. Retraining a compatible temporal model and training fusion are outside
these four steps, so no launcher/website checkpoint switch occurs here.

## Local frequency and short windows

At 0.5-second intervals, the largest YuNet face is resized to 224 pixels. Global
DCT/FFT measurements and four native 112-pixel quadrants supply 824 features:
global statistics plus patch means, maxima and variation. Three-second windows
with 1.5-second stride produce 1,030 features from these means and global temporal
variation, requiring at least three samples spanning 0.9 seconds.

Logistic regression and a small boosted-tree model are compared. Validation selects
either mean window scores or the mean of the highest-scoring quarter. Timed window
scores are preserved for inspection; patch features alone are not a validated
pixel-level explanation. The largest-face frequency policy remains a limitation.

## Running and inspecting

The independent background jobs prepare inputs and run both spatial candidates.
`src.finish_robust` then waits for their completion, encodes mouth features, fits
frequency/motion models, writes validation comparisons, seals choices, replays
the three previously examined test sets, and writes the final report. The
Terminal window only follows `runs/robust_v2/progress.log`; closing that viewer
does not stop the jobs. Logging out, powering off or restarting does.

Important outputs are under `runs/robust_v2`:

- `protocol.json`, `extraction_config.json`, `pairing_audit.json`: policy and provenance.
- `feature_status.json`, `pipeline_status.json`, stage warning logs: progress or failures.
- `spatial/matched_pairs`, `spatial/matched_pairs_blends`: independently selected checkpoints.
- `frequency`, `motion`: fitted models, validation metrics, subset comparisons and locks.
- `evaluation/selection_lock.json`: global freeze before diagnostic replays.
- `evaluation/{celeb_replay,dfd_replay,ffpp_replay}`: coverage, named-head metrics and records.
- `summary/results.txt`: human-readable comparisons, created as stages finish.

Focused checks cover source/compression pairing, matching gaps, continuous windows,
shared real/fake processing, frequency feature dimensions, pooling, missing-head
augmentation and all-missing abstention. An actual paired forward/backward pass
on MPS and real validation-video extraction were also checked before launching.
