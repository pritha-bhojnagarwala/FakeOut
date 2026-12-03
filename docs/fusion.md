# Learned score fusion

This document describes the historical `fusion_v1` baseline. The current
reference-anchored release and its comparisons are documented in
[the improvement campaign](improvement_v4.md).

The demo uses `runs/fusion_v1/model.json` to combine its existing spatial,
temporal, DCT/FFT frequency and hybrid motion models. These four models are
unchanged. The stopped recovery GRUs and newer motion fallback are not included.

## Training and model choice

The input is four whole-video scores and their availability. Dataset, identity,
file name, label, manipulation method and compression are never prediction
inputs. Fusion is trained on saved predictions from the original base-model
validation split; it does not learn from in-sample base-model training scores.
Those videos were previously used for base-model selection, so this development
set is not an independent validation set for the entire pipeline.

Source groups stay together, including source/manipulation pairs and compression
variants. Of 3,183 validation videos, one lacked two usable scores. A deterministic
source-group split assigns 2,344 videos to fusion development and 838 to reserved
calibration. No old test video enters either set. Each domain's groups are split
separately; group size means counts differ from exact 75/25 video proportions.

Four predeclared candidates were compared through four-fold source-group
cross-validation: constant learned weights and three small adaptive gates. Each
candidate ensembles three deterministic seeds, with class/domain/method/video
balancing, parameter shrinkage and label-independent branch dropout. The latter
removes occasional scores during training while retaining at least two branches.
Candidate selection uses average balanced BCE and worst two-class-domain BCE.

The constant-weight candidate won cross-validation: loss 0.4640, versus 0.5945,
0.5716 and 0.6515 for the adaptive candidates. It is therefore the deployed
model. The experiment does not claim that weights adapt to every disagreement
when the simpler candidate validated better. Available branches are renormalized
when a branch is missing.

Each seed learns nonnegative branch weights, positive per-branch logit scales,
branch offsets and a global bias. Their fused logits are averaged. A constrained
slope and bias are fitted on the reserved calibration groups. A single threshold
of **0.6037405263** maximizes class/domain-balanced calibration accuracy subject
to at most 15% genuine false positives in each represented calibration domain.
This budget is a development target, not a guarantee for new videos.

Mean calibration gate shares were spatial 33.42%, temporal 17.16%, frequency
27.68% and motion 21.74%. Because scores also receive learned logit calibration,
these shares are not percentages of causal evidence or a simple weighted average
of the four displayed percentages.

## Frozen diagnostic results

Model, threshold, calibration and source hashes were sealed before loading the
cached test scores. They were not changed after these results. All three test
sets have been examined during earlier development, so these are diagnostic
replays rather than fresh independent confirmation.

| Test set | Fusion coverage | Accuracy | Balanced accuracy | Fake recall | Genuine false positives |
| --- | --- | --- | --- | --- | --- |
| FF++ | 2,000/2,000 | 88.75% | 90.06% | 87.88% | 7.75% |
| Celeb-DF | 100/100 | 72.00% | 73.62% | 69.12% | 21.88% |
| DFD | 3,393/3,424 | 51.58% | 64.77% | 48.07% | 18.54% |

On FF++, spatial alone had 82.84% balanced accuracy with 22.50% genuine false
positives; original motion had 87.15% balanced accuracy on 1,956 covered videos,
with 95.02% fake recall and 20.72% genuine false positives. Fusion raises balanced
accuracy and lowers false alarms, while missing more fakes than motion alone.
Motion's raw accuracy on its covered cohort was higher than fusion's; this is
not an improvement in every metric.

Transfer remains limited. DFD spatial alone reached 71.65% balanced accuracy,
above fusion, with a much higher 42.98% false-positive rate. On Celeb-DF, the
calibration-selected simple mean reached 76.19% balanced accuracy, above fusion.
No post-test model switch was made. DFD is highly fake-heavy, so its 51.58% raw
accuracy must be reported alongside balanced accuracy, recall and coverage.

Full tables, paired source-group bootstrap comparisons and leave-one-branch-out
stress results are in `runs/fusion_v1/evaluation`; the compact table is
`runs/fusion_v1/results.txt`. Source-group intervals do not account for identities
recurring across groups.

## Inference and interface

The model is a roughly 7 KB JSON artifact with a NumPy runtime, requiring no new
video pass. Batched score fusion measured about 0.003 ms per video on this Mac;
the existing face, temporal, frequency and motion extraction still dominate
analysis time. This timing is score fusion only, not whole-video latency.

Runtime checks bind fusion to the exact four top-level model artifacts and
dependent temporal/motion estimators. Nonfinite, out-of-range and non-complete
branch scores are masked. With fewer than two usable branches, fusion abstains.
With two or more it renormalizes available weights. Missing-branch tests are
reported, but they are not a guarantee for every pattern of missing evidence.

The server adds a separate `fusion` object to the result and the shifted recheck
result. The headline decision and percentage use that object. Original branch
results, the spatial graph and motion highlights retain their own meanings;
whole-video fusion does not create frame-level fusion explanations. The four
branch scores remain visible below the headline. The percentage is a learned
model score, not a guaranteed real-world probability or proof of manipulation.

Tests cover missing/invalid evidence, source-group separation, NumPy/PyTorch
agreement during fitting, model identity checks, shifted-result propagation and
headline/branch disagreement. Model artifacts and previous protocols remain
isolated; no commit or push was performed.
