# Branch and fusion improvement campaign

Branch training is complete. The final reference-anchored fusion is deployed at
`runs/improve_v4/anchored/release/model.json`; all frozen test comparisons
are complete. Outputs are in `runs/improve_v4`. Intermediate models
remain archived with their validation decisions and test diagnostics.

## Data separation

All fitting uses the existing FF++, Celeb-DF and genuine LAV-DF development data.
The old source-group training split supplies 8,543 training videos. The original
validation groups are partitioned into 1,281 branch-selection videos, 1,236
fusion-fitting videos and 666 calibration videos. Related source/manipulation
videos and compression variants remain in one partition. Counts are determined
by whole groups, not independently shuffled frames.

New branch fitting sees training videos only. Branch epochs and replacements
are selected on branch-selection videos only. Fusion fitting and grouped
cross-validation use the fusion-fitting partition only. Final score calibration
and the deployment comparison use the calibration partition. Previous parent
models had used the full original validation split for model selection; these
new partitions do not turn those legacy models into independently validated
models. Source-group separation is not a claim of identity separation.

Previously examined FF++, Celeb-DF and DFD tests remain outside fitting, threshold
selection and deployment choices. Their eventual replays are development
diagnostics, not new independent confirmation. No new dataset or ResNet50 is used.

## Individual branches

- **Spatial:** two fresh heads on the fixed, previously validation-selected
  matched-pair ResNet18 encoder. A linear head starts from that encoder's paired
  classification head; a small normalized MLP adds limited capacity and dropout.
  The original deployed spatial branch remains a retention candidate.
- **Temporal:** fresh GRUs on the matching 512-dimensional encoder features.
  One uses the ordered features directly; another projects features together
  with their differences before the GRU. Windows contain eight genuine sampled
  observations, with at least three required. Training sometimes removes the
  first observation of a window; it does not invent intervening frames or join
  tracks across gaps. These experiments use the verified one-second crops.
- **Frequency:** a small learned CNN uses log FFT magnitude, log DCT magnitude
  and high-pass residual maps from face crops. DC components are suppressed,
  and maps are standardized and reduced to 32 by 32. Training includes mild
  map noise and band masking. It is compared with the existing half-second
  DCT/FFT classifier; the learned candidate uses up to eight uniformly spaced
  one-second crops, as recorded in its feature configuration.
- **Motion:** regularized logistic and small boosted aggregates learn from
  the mixed-domain motion heads' previously saved source-group out-of-fold
  training predictions. They support partial evidence with at least three
  usable checks. Missing scores have an explicit mask, and random head dropout
  is independent of labels. The existing hybrid aggregate remains a candidate;
  replacing it is not assumed to improve every classifier.

Neural heads use balanced training weights, modest label smoothing, weight
decay, gradient clipping, at most 20 epochs and patience three. Training-only
hard-example mining increases attention to videos with larger previous-epoch
loss. Its bounded raw factors are renormalized to preserve original mass within
each class/domain/manipulation stratum. Validation and test errors are never
fed into hard-example mining. Resuming a run restores its own optimizer, random
state and hard-example weights.

Each replacement must reduce branch-selection loss by at least 1%, retain both
FF++ and Celeb-DF balanced accuracy within two percentage points of the calibrated
reference, and retain at least 99% of its coverage. If none qualifies, the
existing branch is retained. Scores and cutoffs are calibrated without any test
input.

## Fusion

Candidates include regularized constant weighting, two small quality-conditioned
gates and a small boosted model. Inputs contain branch scores, availability and
disagreement, plus measured crop sharpness, intensity, contrast, clipping,
detector confidence and usable-frame coverage. For selected learned heads,
aligned-window score spread and upper quantiles preserve some local evidence
that a whole-video average loses. These summaries do not create a proven
frame-level manipulation localization model.

No identity, file name, dataset name or label enters prediction. Metadata is
used only for splitting, weighting and reporting. Missing branches also mask
their local evidence summaries. Candidate selection combines 75% grouped
out-of-fold balanced loss with 25% worst leave-domain-out loss within the fusion
fitting partition. Ensemble members use deterministic seeds. Score calibration
and a single cutoff are fitted on the separate calibration groups, targeting
at most 15% genuine false positives per represented calibration domain.

Automatic deployment requires lower balanced calibration loss, FF++ and
Celeb-DF balanced accuracy retained within one percentage point, no reduction in
their mean balanced accuracy, and live CPU inference agreement with cached
validation predictions. This is a development deployment rule, not an external
false-positive guarantee. Test scores cannot change which candidate is deployed.

## Version-retaining extension

The first four-score fusion failed its FF++ calibration retention check and was
not deployed. A separate, sealed extension therefore learns from both the original
and individually selected new versions of each branch. Its training module reads
only the development-score files; the trigger was the validation veto, not a
test result. The parent checkpoints, predictions and seals remain unchanged.

The extension compares two regularized constant gates and a small quality gate
using the same grouped and domain-holdout development procedure. The stronger
regularized constant gate wins. Three seeds learn positive expert calibration and
weights over eight expert slots, grouped into spatial, temporal, frequency and
motion. Available weights renormalize when evidence is missing. Two versions of
one branch do not count as two usable branches. The final score requires at least
two distinct branches.

On the 666 calibration videos, the extension retained the previous fusion's
89.53% FF++ balanced accuracy, improved Celeb-DF from 74.86% to 99.04%, and reduced
genuine false alarms. These are calibration results, not final test estimates.
The cutoff was fixed at 0.7783634286 before the extension opened test records.
Its actual CPU prediction and a phase-shift recheck matched the cached validation
scores, and the restarted website passed a real validation-video upload.

This intermediate version's completed 100-video Celeb-DF replay gave 87.00% accuracy, 90.44%
balanced accuracy, 80.88% fake recall and no flags among its 32 genuine videos.
The previous fusion had 73.62% balanced accuracy and 21.88% genuine false positives
there. Zero flags in 32 genuine inputs does not establish a zero population
false-positive rate. Its FF++ balanced accuracy fell to 87.03%. Its separate
branch-selection validation check also showed an FF++ ranking/accuracy regression,
despite retaining point accuracy on the smaller calibration subset. It was
superseded by the stricter reference-anchored release below. Intermediate tables
remain in `runs/improve_v4/retention/results.txt`.

That intermediate model's branch cards describe learned within-branch version
ensembles, and the headline combines those groups. Their group weights and scores
decompose the fusion's weighted logit calculation; they are not causal evidence
percentages. The spatial graph and motion highlights remain evidence from the
selected underlying scorers, not a pixel-level explanation of the global ensemble.
Quality-conditioned gates were tested but did not validate better; the deployed
model does not claim to change its weights for each clip's quality.

## Final reference-anchored release

The final model retains the original fusion logit and learns a correction bounded
to plus or minus two logits. The correction uses original/improved branch scores,
their availability, disagreements and the reference margin. A squared-correction
penalty discourages unnecessary movement of the original decision. Three seeds
are ensembled. Four penalty strengths were compared using source-group folds and
leave-domain-out validation; the selected strength is 0.1. FF++ out-of-fold AUC
must stay within 0.5 percentage points of the reference.

The initial calibration-only cutoff failed the separate secondary-development
accuracy check. The released model therefore keeps the same learned weights and
fits a source-group-stable cutoff across both held development subsets, excluding
all fusion-fitting videos. The cutoff maximizes the worst improvement across
FF++/Celeb-DF and the two subsets, under a 15% genuine FPR target per represented
domain. Three-fold source-group cross-validation checks the cutoff procedure.
Because both subsets now help choose the operating point, their combined metrics
are development/calibration results, not an independent final validation estimate.

On these held development inputs, FF++ balanced accuracy is 91.98% versus 91.25%
for the old model; Celeb-DF is 89.02% versus 83.93%. Cutoff cross-validation gives
91.30% FF++ and 85.68% Celeb-DF balanced accuracy. The operating threshold is
0.57256539498. No test record is read by either residual fitting or the release
calibration module. Source, model and selection locks precede this release's
test replay. Legacy parent-selection reuse remains a limitation.

Completed frozen diagnostic comparisons:

| Dataset/model | Accuracy | Balanced accuracy | Fake recall | Genuine FPR |
| --- | --- | --- | --- | --- |
| FF++ / previous fusion | 88.75% | 90.06% | 87.88% | 7.75% |
| FF++ / final anchored release | 90.70% | 90.34% | 90.94% | 10.25% |
| Celeb-DF / previous fusion | 72.00% | 73.62% | 69.12% | 21.88% |
| Celeb-DF / final anchored release | 86.00% | 88.05% | 82.35% | 6.25% |
| DFD / previous fusion | 51.58% | 64.77% | 48.07% | 18.54% |
| DFD / final anchored release | 53.11% | 67.36% | 49.32% | 14.61% |

On FF++, misses fall from 194 to 145 manipulated videos, while genuine false
alarms rise from 31 to 41. Its 0.28-percentage-point balanced-accuracy gain is
small and must be interpreted with the paired source-group uncertainty interval.
On Celeb-DF, genuine false flags fall from seven to two out of 32 genuine inputs.
DFD covers 3,393 usable videos out of 3,424 attempted, with identical coverage
for both models. It catches 38 more manipulated videos and falsely flags 14
fewer genuine videos. The paired source-component bootstrap interval for its
balanced-accuracy change is +1.22 to +4.13 percentage points (2,000 replicates,
49 source groups, not identity-clustered). DFD fake recall remains only 49.32%,
so cross-dataset reliability is still limited. These are previously examined
datasets, not fresh independent tests. Complete results are in
`runs/improve_v4/anchored/release/results.txt`.

The final website shows the selected improved branch scores, with the original
version as a fallback when needed. Original-reference and adapted scores remain
in the structured result for traceability. The headline is the reference fusion
plus its learned bounded correction; there is no single fixed table of four
weights describing that nonlinear correction. The graph and heatmaps remain
evidence from the underlying scorers, not a causal explanation of the final score.

Actual CPU predictions matched cached validation predictions, including a
phase-shift recheck. A real website upload verified the deployed model identity.
Native playback and previously prepared-video byte-range seeking were also checked
after service restart. The selected branch pipeline added about three seconds on
one 15.84-second validation clip (roughly 14 to 17 seconds including process startup,
with other diagnostic jobs running). This is not a general latency guarantee or a
separate benchmark of the tiny final residual calculation.

## Operation and verification

Shared feature preparation reads 173,334 checksum-verified existing face crops
and extracts encoder features, spectral maps and quality measurements in one
batched Apple GPU pass. It avoids re-decoding all training source videos.
Records and checkpoints are resumable. The persistent coordinator waits for
features, trains branches, selects branches, trains fusion, checks runtime
parity, replays the existing test sets, writes a report and applies the
validation-approved website update. Jobs do not require an open Terminal.

Progress: `runs/improve_v4/progress.log` and `status.json`. Motion has a separate
`motion-progress.log`; stage error logs identify routine failures. Selected
models, source files and original model bindings are hash-checked. Native
preflight verified crop pixels, tracking windows, quality and spectral features
against the existing cache and exercised backward passes for all five heads on
MPS. Isolated end-to-end checks exercised training, saving, CPU export and resume
for every neural candidate.

The final deployed extension has its own progress, status, model/selection locks
and deployment verification in `runs/improve_v4/anchored/release`. The superseded
eight-expert experiment remains in `runs/improve_v4/retention`. Its replay reuses the
identical frozen parent test records, avoiding a second video decode pass. FF++
replay runs on disjoint records alongside the slower external-video replay.

Deployment waits until the website is idle, keeps its prior launcher, checks
the restarted service and restores the prior launcher if startup fails. Original
uploads remain inference inputs; browser playback copies remain separate. The
fusion headline, branch scores, spatial graph and motion overlays retain their
individual meanings. No commit or push is authorized or performed.

All campaign coordinators and evaluation workers completed. Final verification
passed 48 Python checks and 16 interface checks. Original transfer and robustness
model seals remain unchanged. A browser recheck with the final deployed model
completed with no browser errors and a ready video player; the original 000.mp4
example remained unflagged, with a 14.6% phase-shift fusion score. Scores can
vary across sampling phases and should not be interpreted as probability guarantees.
