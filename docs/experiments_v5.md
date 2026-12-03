# Five controlled follow-up experiments

These experiments are authorized together and run locally on Apple Silicon.
They use the existing development data; existing test cohorts remain excluded
from all fitting and choices. The current anchored release remains the baseline.

1. **Dense temporal evidence:** two real two-second face sequences per video,
   sampled at 8 Hz, compared with an eight-observation 1 Hz GRU using the same
   selected encoder. YuNet detects faces at every sampled instant. Each sequence
   needs at least eight observations from one uninterrupted primary-face track.
   No missed observations are interpolated or joined across gaps.
   Dense and sparse inputs use the same JPEG92 storage round-trip so the
   comparison does not accidentally learn a difference in crop file format.
   Diagnostic shuffled-order and repeated-first-frame controls test sensitivity
   to temporal changes. They are not real-video predictions or selection inputs;
   sensitivity alone does not establish learned forgery motion.
2. **Encoder adaptation:** selectively fine-tune ResNet18 layers 3 and 4, with
   frozen normalization statistics and a fresh optimizer. Compare against the
   existing matched-pair encoder. No ResNet50 is trained.
3. **Corruption robustness:** repeat exactly the encoder experiment with
   label-independent JPEG re-encoding, resizing, blur, crop and brightness
   augmentation. Compare clean performance and a fixed face-crop stress suite,
   including actual H264 CRF35 encoding. This does not establish robustness to
   re-encoding a whole source video before face detection.
   Final encoder selection combines clean loss with worst crop-stress loss and
   requires clean FF++/Celeb-DF balanced accuracy to remain within two points.
4. **Aligned-window fusion:** compare pooled window evidence and a small learned
   attention aggregator with a control that uses only whole-video scores.
   Spatial, dense temporal and frequency evidence cover
   the same regions; motion remains global context. Learned corrections to the
   current fusion are bounded. Video labels provide weak supervision; local
   scores and highlights are not verified manipulation localization.
5. **Uncertainty and targeted rechecks:** test a small uncertainty-margin grid
   using grouped out-of-fold fusion predictions, then evaluate on calibration
   groups. Run one phase-shift resample of the two inspected dense regions on
   difficult development cases and separate random control groups. Average
   rechecks only if loss improves among actual policy-triggered cases on both
   branch-selection and calibration groups, with enough examples of both labels.
   A rejected fusion is never
   promoted through rechecking. Report coverage, unresolved cases and errors
   over all inputs alongside decided-only accuracy.

All 8,543 training videos are eligible for branch fitting. The existing source
groups and compression families remain in their original partitions. Encoder
training uses two real crops per video per epoch, rotating the selected indices;
selection uses fixed crops. Training can stop early. This is bounded sampling
across the training videos, not use of every frame in every epoch.

Epoch and branch selection use `branch_selection`; fusion training uses
`fusion_fit` with source-group cross-validation and domain holdouts. Calibration
is reserved for operating points and final eligibility checks. Parent models
have previously used these development groups, so neither this reuse nor any
replayed test result is a new independent confirmation. Source-group separation
also does not establish identity separation.

The current model is replaced only by a validation-approved, runtime-verified
candidate. Failed candidates remain documented experiments. Replays happen
after selection is frozen and cannot alter deployment choices. Original model
files remain intact. No commits or pushes are authorized.

Fusion also needs ranking and balanced-accuracy retention on the separate
branch-selection development subset and a three-fold source-group operating
point cross-check. These additional development guards precede fusion fitting;
they do not turn the reused parent validation groups into fresh holdouts.

Live logs and checkpoints are in `runs/experiments_v5`. `encoder-progress.log`
and `dense-progress.log` show the first concurrent stages; `progress.log` tracks
the remaining coordinator stages. `status.json`, `dense_status.json`, per-model
history, selection locks, native preflight results and final reports preserve
the outcome without needing an open Terminal window.

To start or resume the workflow in the existing native environment:

```bash
.venv-mac/bin/python -m src.launch_experiments5
```

The launcher preserves completed selections and avoids duplicating active jobs.
Dense-crop exact-duplicate separation is checked before GRU fitting. The first
audit found 375,089 observations and no identical crops across development
partitions. This checks exact crop duplication, not identity separation.

## Completed development decisions and diagnostic cohorts

Both encoder runs stopped after six epochs and selected epoch four. The
corruption-trained encoder won the clean/stress comparison: objective 0.41594
versus 0.48571 for its starting encoder. Severe H264 crop compression remained
problematic: its stress balanced accuracy improved, but genuine false flags
also increased. The new encoder is an experimental candidate, not the live
website encoder.

Both GRUs stopped after four epochs and selected epoch one. Dense sampling had
slightly lower calibrated selection loss (0.35403 versus 0.36051). Its diagnostic
accuracy gains were mixed across datasets. Shuffled and repeated-frame controls
also show that high accuracy does not establish learned manipulation-specific
motion.

Pooled window evidence won the fusion comparison. It failed the secondary
development accuracy and source-group cutoff checks, so the live detector keeps
the previous branch weights and fusion. The rejected candidate's completed
FF++ diagnostic illustrates why raw accuracy alone is insufficient: accuracy
rose from 90.70% to 91.10%, but balanced accuracy fell from 90.34% to 87.88% and
genuine false flags rose from 41 to 70 out of 400 genuine videos. It caught 37
additional manipulated videos while falsely flagging 29 additional originals.
Its Celeb-DF accuracy was 95%, versus 86% for the retained model; that result
did not override the frozen validation decision.

The uncertainty policy was approved and deployed. On calibration groups, it
decided 618 of 666 videos; error among those decisions was 5.99%, versus 8.11%
when deciding every video. The 48 unresolved cases are not counted as correct.
Phase-shift scores changed in 217 of 224 development rechecks, but averaging
did not consistently improve loss; automatic averaging remains disabled.
Manual phase-shift rechecking remains available.

Completed website-outcome diagnostics:

| Dataset | All scorable forced-decision accuracy | Decided / total | Accuracy among decided | Uncertain |
| --- | ---: | ---: | ---: | ---: |
| FF++ | 90.70% | 1,877 / 2,000 | 92.75% | 123 |
| Celeb-DF | 86.00% | 80 / 100 | 92.50% | 20 |
| DFD | 53.11% | 2,861 / 3,424 | 52.85% | 532 |

These are different operating modes, not a claim that the unchanged underlying
fusion became more accurate. FF++ website outcomes include 31 false genuine
flags and 28 unresolved genuine videos; Celeb-DF includes zero false genuine
flags among 28 decided genuine videos and four unresolved genuine videos.
Zero false flags in that small set does not establish a zero population rate.
DFD also has 31 unavailable videos. Its decision coverage is 83.56% of all
attempted inputs, and uncertainty does not improve accuracy among decided
cases. The website still misses 1,310 manipulated DFD videos with confident
no-flag outcomes; this policy is not a general detector of unfamiliar inputs.

The rejected experimental fusion reaches 61.21% DFD accuracy and 69.78%
balanced accuracy, with 19.38% genuine false positives, versus 53.11%, 67.36%
and 14.61% for the retained model. This diagnostic tradeoff does not change the
development decision. Dense temporal sampling has only a small DFD balanced
accuracy advantage over its matched sparse control (69.16% versus 68.93%)
and more genuine false flags (16.71% versus 12.64%).

Actual CPU predictions matched the prepared feature pipeline, including the
candidate evidence even though it was not deployed. A browser calibration
example displayed “Uncertain result” with a 52.1% score, working review
timestamps and video playback. Previously prepared video byte-range seeking
also survived the service restart. All five experiments and the three diagnostic
cohorts are complete. The [complete report](../runs/experiments_v5/summary.md)
includes individual branch comparisons, temporal controls, false-positive
rates and every uncertain or unavailable outcome. The software checks comprise
61 Python checks and 18 interface checks; these do not establish model accuracy.
