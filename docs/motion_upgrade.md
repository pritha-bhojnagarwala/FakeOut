# Motion upgrade experiment

This is a new validation-only comparison. No ResNet50 is trained. Existing
spatial, temporal, frequency and motion checkpoints are preserved.

## Planned comparisons and safeguards

1. Shared 10 Hz extraction must reproduce the old motion and audio scores.
   The runtime caches measurements by video content, extractor dependencies,
   mode and landmarker hash; corrupted cache payloads are recomputed.
2. Logistic regression is compared with fixed 7/15-leaf gradient boosting heads.
   For dense records, a small temporal convolutional head also sees the ordered
   measurements. Head selection uses training-only, source-group holdouts.
   Selection is repeated inside each outer fold before creating aggregate OOF
   predictions. Validation selects thresholds, not model families.
3. Dense single-face tracking uses 25 Hz, MediaPipe smoothing, relative 3D pose
   normalization and gates for tiny eyes, extreme side views, clipped faces and
   severe blur. These are experimental gates; coverage must be reported alongside
   errors. MediaPipe depth is not calibrated physical 3D geometry.
4. Local optical flow is calculated at approximately 10 Hz and half resolution.
   The face-contour/background relative flow is normalized by elapsed time.
   Three-second windows do not cross tracking gaps. Eye opening is normalized
   to each window's 80th percentile in the sequence candidate.
5. All 6,000 FF++ training and 2,000 validation inputs retain the locked source
   grouping. A deterministic hash sample adds 2,000 genuine LAV-DF official train
   clips. A separate 1,000 genuine official dev clips measures external false
   positives. No official LAV-DF test videos are extracted. FF++ test is excluded.
   Genuine domains share half the training loss; four fake methods share the rest.
   This does not establish identity separation between the two datasets.
6. A separate mouth candidate uses the authors' LRW-pretrained visual speech
   frontend and ResNet18 (not an FF++-trained LipForensics checkpoint). It processes
   up to three contiguous 29-frame mouth clips per video; only windows sampled
   at at least 23 Hz qualify. Our eye-line MediaPipe alignment differs from the
   authors' 68-landmark mean-face alignment, so this is not a reproduction claim.
   Official normalization uses a central 88px crop, /255, mean .421 and std .165.
   Pooled mean/std embeddings train a separate logistic head selected on an inner
   training source split. The embedding may retain appearance information.

The upstream speech model and code are for research/private study and comparative
research prototypes. Their license is retained at third_party/lipreading/LICENSE.
Source: https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks
Weights: https://drive.google.com/file/d/1vqMpxZ5LzJjg50HlZdj_QFJGm2gQmDUD/view

## Evaluation and release rules

Named visual heads use a 10% validation authentic false-positive budget. Aggregate
motion uses the old 21.75% budget and additionally reports a 10% operating point.
Compare on the full covered cohort and on the intersection with the baseline;
report abstentions and external genuine coverage. Dataset video labels do not
provide physiological or frame-level event ground truth. Named flags cannot
claim that a specific blink, gaze or movement is physically abnormal.

Keep the existing named outputs. Replace the aggregate only if validation
balanced BCE and detection at matched FPR improve without a major coverage loss.
Candidate selection also requires at least as many total fake detections across
all 1,600 manipulated inputs, treating abstentions as undetected, and no more
than four additional false flags across the 400 authentic inputs. Independent
genuine coverage must retain at least 95% of baseline coverage, with its false
positive rate no more than one percentage point above baseline.
External genuine false positives are a separate check, not general deepfake
accuracy. New head selection and any deployment choice remain development
decisions; a fresh final evaluation is still needed before final claims.

Training progress: runs/motion_upgrade_v1/progress.log.
Extraction state: runs/motion_upgrade_v1/status.json.
The current website remains independent of the Terminal progress window.
On this fanless Mac, the heavy CPU extraction phase is prioritized. The mouth
GPU encoder and additional genuine-data comparison resume from caches afterward
to avoid CPU/GPU contention. All 11,000 extraction inputs remain in the protocol.

## Initial verification

Shared extraction reproduced all nine existing visual scores and the optional
audio score on six clips: one original, one clip from each fake method and one
audible LAV-DF clip. The first pilot reduced the two extraction passes from
0.822 seconds to 0.449 seconds; this is one short clip, not an end-to-end speed
claim. API upload checks exercised all ten named checks and verified cache reuse.
Their timings occurred during heavy background extraction and initial font-cache
creation, so they are not a clean performance benchmark.

Tests cover training weight mass, event order, window timing/gaps, cache
invalidation/corruption, original pose invariance and audio feature sanity.

An initial nonexpert visual review labels 27 selected training frames in
runs/motion_upgrade_v1/event_review/blink-review.csv. Fifteen clear open/closed
frames agree with the thresholded measurements. Three partial frames and nine
unclear compressed frames are excluded. This is a tiny selected sanity check,
not independent accuracy evidence, event-duration truth or unnatural-blink labels.

## Website switch — 26 November 2026

The local demo now uses `runs/motion_upgrade_hybrid_v1/model.json`. The hybrid
combines nine named measurement heads with the LRW-pretrained mouth embedding
head. Lip/audio alignment remains a separate optional check. Spatial remains
the main verdict pending future four-branch fusion.

All 11,000 extraction inputs completed without errors. Four candidates were
trained and compared; the hybrid passed the development selection gates.
On covered FF++ validation clips, its recall is 92.98% at 21.54% false positives
(1,943 covered inputs), versus 77.64% at 21.61% for the old model (1,918 inputs).
Coverage differs; paired comparisons are in the saved comparison report. These
are development results and the final test remains untouched. Low-rate video
can lack sufficient evidence for the pretrained mouth head.

A real website upload completed with all eleven named checks and the expected
new model checksum. Fifteen motion/audio tests and six local website tests
passed. The previous launcher is saved beside the selected model for rollback.

## Frozen final evaluation and removal study — 26 November 2026

The frequency DCT+FFT and deployed hybrid motion models are locked before
reading final test scores in `runs/final_remaining_branches_v1/selection_lock.json`.
The evaluation processes all 2,000 existing source-group test videos, records
coverage and named heads, and never fits weights or changes thresholds. It
resumes checked per-video records after interruption. Spatial/temporal previously
evaluated this same split. FF++ contains no audio, so this does not establish
held-out lip/audio alignment performance.

A separate removal study at `runs/motion_upgrade_hybrid_v1/validation_ablation.json`
uses only saved training OOF predictions and validation data. Every subset
refits its aggregate on training OOF scores; every comparison uses the identical
1,943-video validation cohort and 903-video external genuine cohort. Thresholds
use the same validation false-positive budget. The website is unchanged by this
study. Removing blinking raises detection from 92.98% to 93.30% (net five fake
videos). Removing face-shape stability raises it to 93.24% (net four). Gains are
small and uncertainty intervals reach zero. Boundary motion is weak alone but
removing it loses five net detections. Removing the learned mouth head drops
detection to 69.29%; it should be retained. No deletion is justified solely by
a head's standalone detection rate. These development comparisons do not use
the final test to choose a subset.

For an additional dataset, prefer the official Celeb-DF v2 518-video testing
list, preserving its real/fake labels and using frozen FF++ thresholds. Obtain
access from https://github.com/yuezunli/celeb-deepfakeforensics . An author-approved
link or local copy is still needed. This is a separate generalization test,
not threshold calibration or training. Check exact duplicate hashes against
training footage; lack of exact duplicates alone does not prove identity
separation across web-sourced datasets. LAV-DF is not wholly unseen because
genuine LAV-DF training clips already helped train the motion upgrade.

The user-supplied `Celeb-DF.zip` contains v1 (158 Celeb-real, 250 YouTube-real,
795 synthesized videos), not v2. `src/evaluate_celeb_df.py` identifies the
version from archive contents, locks the deployed four models and thresholds,
and extracts only the official 100-video v1 test list (38 real, 62 fake).
Archive labels 1=real/0=fake are explicitly mapped to the project convention.
CRC validation and exact hash checks against all known FF++ and extracted
genuine LAV-DF records precede scoring. This is a separate external evaluation
at `runs/celeb_df_v1_frozen_v1`; no external scores are used for selection.
The root archive is preserved. V2 remains a separate future benchmark.

The completed v2 archive contains the official 518-video test (178 real, 340
fake). Ninety test files exactly match v1 test files, with consistent labels.
The summary separately reports the 428 v2 files absent from the v1 list by hash.
For runtime efficiency the partially completed v2 evaluation resumes through
`evaluate_celeb_df_parallel.py` with two disjoint workers. The original model
lock, original evaluator and completed predictions remain unchanged; the new
driver and its manifest are pinned in `parallel_driver.json`. The original
evaluator validates the completed caches and writes the primary final report.

## Completed frozen visual tests — 26 November 2026

All 2,000 FF++ final test inputs and both official Celeb-DF test lists were
processed without inference failures. Weights and thresholds were frozen before
the evaluations. Coverage excludes inconclusive videos in the metrics below.
The website continues to use the full hybrid; no test-selected reduced model
was deployed.

### FF++ final test

| Branch | Covered | Accuracy | Fake detection | False positives | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| spatial | 2000 | 86.05% | 88.19% | 22.50% | 82.84% |
| temporal | 2000 | 86.40% | 89.31% | 25.25% | 82.03% |
| frequency | 2000 | 66.90% | 66.19% | 30.25% | 67.97% |
| motion | 1956 | 91.87% | 95.02% | 20.72% | 87.15% |

### Celeb-DF v2 official test

| Branch | Covered | Accuracy | Fake detection | False positives | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| spatial | 518 | 74.52% | 95.29% | 65.17% | 65.06% |
| temporal | 518 | 74.13% | 95.59% | 66.85% | 64.37% |
| frequency | 518 | 66.22% | 86.47% | 72.47% | 57.00% |
| motion | 510 | 40.39% | 11.64% | 4.57% | 53.54% |

The motion model covers 1,956/2,000 FF++ videos and 510/518 v2 videos. Its
strong FF++ performance does not transfer to v2: 296 of 335 covered v2 fakes
are missed. Other branches flag 65–72% of v2 genuine videos. The larger issue
is cross-dataset generalization; removing one named check does not resolve it.

All thirteen predeclared aggregate variants were fit from training OOF scores,
with cutoffs fixed on validation, before external comparison. Removing the
visibility/occlusion head improves balanced accuracy by 0.96 points on FF++,
0.81 on v1 and 1.06 on v2 (1.23 on the v2 subset absent from v1 by hash).
On FF++ this removal loses ten fake detections and clears ten genuine flags;
on v2 it gains nine net fake detections and adds one genuine false flag. It is
a candidate for removal, with a sensitivity/specificity trade-off. Removing
head–face consistency has a very small positive/neutral effect across these
reports. Removing the learned mouth head hurts all tested cohorts. Blinking,
gaze and boundary removal have mixed effects; weak standalone performance
does not establish that a head is useless in the combined score.

These differences are descriptive. Choosing a reduced model using the held-out
comparisons turns that choice into development and calls for fresh confirmation.
V1/v2 share 90 exact files and are not independent replication sets. The summary
also reports the 428 v2 files absent from v1, and an identical-cohort FF++ comparison
for all four branches. No physiological abnormality ground truth is available.

Detailed primary reports: `runs/final_remaining_branches_v1/report.json`,
`runs/celeb_df_v1_frozen_v1/report.json`, `runs/celeb_df_v2_frozen_v1/report.json`.
All named heads and removal metrics: `runs/motion_removal_frozen_v1/*_report.json`.
Combined tables: `runs/branch_evaluation_progress/results.txt` and `results.json`.
The reproducible comparison figure is `motion_removal_effects.png` in that
directory. The optional lip/audio final test is a separate controlled-offset
task on all 6,906 genuine official LAV-DF test clips; it remains outside the
visual motion aggregate and the main verdict.
