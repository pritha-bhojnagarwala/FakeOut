# Transfer experiment v1

This completed experiment adapted the existing four branches to additional training
footage. It did not train or select a four-branch fusion model. The local demo
retains its existing models; these test reports did not automatically replace them.

## Completed results

Training, the fresh Celeb-DF test and the independent DFD test completed without
processing failures. Seven byte-identical genuine archive entries were deduplicated:
the DFD test includes 356 genuine and 3,068 fake videos, 3,424 distinct inputs.
Missing predictions remain unavailable and are excluded from covered-only metrics.

The following values are **balanced accuracy**, averaging genuine specificity and
fake recall. “Original” uses the originally deployed threshold; “adapted” uses the
threshold frozen from this experiment's validation data.

| Branch | Fresh Celeb-DF original | Fresh Celeb-DF adapted | DFD original | DFD adapted | DFD coverage |
|---|---:|---:|---:|---:|---:|
| Spatial | 71.88% | 94.03% | 71.65% | 71.70% | 3,393/3,424 |
| Temporal | 73.44% | 88.14% | 69.56% | 69.73% | 3,392/3,424 |
| Frequency | 64.25% | 79.41% | 57.87% | 53.06% | 3,407/3,424 |
| Motion | 52.34% | 76.51% | 57.05% | 54.37% | 2,141/3,424 |

Celeb-DF gains are substantial on this small adapted-domain source holdout. DFD
does **not** establish a broad improvement over the originally deployed models:
spatial and temporal balanced accuracy are nearly unchanged, and the other two
branches decline. Paired source-component bootstrap intervals for spatial and
temporal DFD gains over the original both include zero. Identity overlap and
shared actors across source components remain limitations.

The adapted spatial model reduces DFD genuine false positives from 42.98% to
13.20%, while fake recall falls from 86.27% to 56.60%. Temporal similarly reduces
false positives from 50.84% to 10.67%, while fake recall falls from 89.95% to
50.13%. These are different trade-offs, not across-the-board accuracy gains.
All four candidates improve balanced accuracy over **validation-recalibrated**
originals on DFD, so the reports retain that comparison alongside the original
deployed operating points rather than substituting it for them.

Spatial (epoch 8) and temporal (epoch 4) passed the predeclared validation gates.
Frequency and motion failed the FF++ validation-retention gate despite improving
Celeb-DF. Their candidates remain experimental. DFD motion coverage is only 62.53%;
its covered-only score must not be read as performance on every input. Most
individual adapted motion heads are near 50–53% DFD balanced accuracy; the learned
mouth head reaches 57.26%. Named-head metrics, fixed cutoffs, coverage and source-group
uncertainty are preserved in the summary artifacts below. No new fitting, threshold
tuning, or classifier removal was performed after opening either test.

## Data and separation

All original FaceForensics++ source-group assignments remain unchanged: 6,000
training, 2,000 validation, and 2,000 previously examined final-test videos.
The FF++ final test does not contribute to fitting or threshold selection here.

The new Celeb-DF protocol excludes both previously examined official test lists
and any clips linked through either possible original-source identifier in fake
filenames. The remaining 826 clips form 69 connected source components, split
with seed 20261126:

| Partition | Genuine | Manipulated | Total | Components |
|---|---:|---:|---:|---:|
| Train | 140 | 403 | 543 | 43 |
| Validation | 43 | 140 | 183 | 13 |
| Fresh test | 32 | 68 | 100 | 13 |

People can recur across partitions. This is a source-group holdout within the
adapted Celeb-DF domain, not an identity-disjoint or third-dataset test. Its 100
clips provide limited precision. Test video pixels remain unopened until all
model choices and thresholds are sealed.

The same deterministic 2,000 genuine LAV-DF training clips and 1,000 genuine dev
clips previously used by the visual motion experiment supply additional genuine
examples. LAV-DF test footage is excluded. These clips do not supply a fake LAV-DF
class or evidence of detecting its manipulations.

The separately supplied `archive.zip` contains Google DeepFakeDetection (DFD):
363 original and 3,068 manipulated videos, 3,431 in total. This is not DFDC.
Every labelled, byte-distinct clip absent from prior project datasets is reserved
for external evaluation, with no model fitting, threshold selection, or sampling
by predictions. Folder labels are verified; ZIP CRCs, video hashes, and exact
overlap exclusions are checked during preparation. Conservative components join
both actor/scene source identifiers; actors can recur across components. Exact
hash checks cannot detect every transcoded duplicate.

## Training and selection

Training gives half the loss mass to genuine videos and half to manipulated
videos. Within a class, represented domains receive equal mass; fake FF++ methods
receive equal mass within FF++; videos contribute equally within those categories.
Frame/window counts do not give longer videos extra total weight. Dataset identity
is used only for balancing and validation diagnostics, never as an inference input.

- **Spatial:** continue the locally trained ResNet18 weights with a fresh optimizer;
  layer4 learning rate 0.00001 and classifier learning rate 0.0001. Other encoder
  layers and batch-normalization statistics remain fixed. Label-independent JPEG,
  resize, blur, flip, and color augmentation; up to 8 crops per training clip per
  epoch; at most 8 epochs, patience 3. Select using validation loss, then calibrate
  on all eligible validation samples. This is adaptation of the original local
  model, not a new ImageNet-from-scratch experiment.
- **Temporal:** encode the new training/validation crops with the selected adapted
  spatial encoder. Train a fresh GRU with 64 hidden units, windows of 8 samples
  (minimum 3), learning rate 0.001, at most 12 epochs and patience 3. The GRU's
  encoder hash is pinned to the selected spatial checkpoint.
- **Frequency:** retain the 206 DCT/FFT features from half-second face samples.
  Compare logistic regression and two small boosted-tree families. A bounded
  validation-only genuine-cost refinement is recorded separately from the initial
  uniform-cost run. Preserve unsuccessful candidates and retention failures.
- **Motion:** retain the existing measurements and frozen speech-pretrained mouth
  encoder; retrain the named classifiers on mixed domains. Use 3 source-group
  folds for out-of-fold aggregate inputs. Mouth classifier family selection uses
  an inner training-only group split. Compare aggregates with all heads and with
  occlusion excluded using validation only. Retain individual named outputs.

Selection loss averages class/domain-balanced binary cross-entropy and the worst
two-class domain's balanced cross-entropy. One global cutoff is selected for each
model to keep genuine false positives at or below 10% in every represented
validation domain. This validation target does not guarantee a 10% external FPR.
The original model is also recalibrated on the same validation data to distinguish
weight adaptation from threshold adjustment.

Before opening the fresh holdout, replacement eligibility requires all of:

1. At least 3 percentage points of Celeb-DF validation balanced-accuracy improvement
   over the recalibrated original.
2. FF++ validation balanced accuracy within 2 points of the stronger original or
   recalibrated-original result.
3. Celeb-DF validation AUC no more than 1 point below the original.
4. At most 10% genuine false positives in each validation domain.

Failed gates are retained as negative findings. All four validation-selected
candidates are still compared diagnostically on the frozen tests. Test results
cannot be used for new fitting, calibration, head removal, or model selection.
Spatial and temporal deployment must retain a compatible encoder/GRU pair.

## Artifacts and progress

All experiment artifacts are in `runs/transfer_v1`:

- `protocol.json`, `manifest.json`: split assignments, sample provenance and hashes.
- `spatial`, `temporal`, `frequency`, `motion`: candidate weights and validation reports.
- `final/selection_lock.json`: model/source hashes and cutoffs fixed before the
  fresh Celeb-DF source-group test; `final/report.json` appears on completion.
- `external/protocol.json`, `external/selection_lock.json`, `external/report.json`:
  complete DFD archive selection, frozen inputs and external results.
- `summary/results.txt`, `summary/diagnostics.json`: generated comparisons,
  individual motion-classifier metrics, and paired source-component bootstrap
  uncertainty once evaluations are complete.
- `progress.log`, stage warning logs, `background_jobs.json`: live progress and
  independent background process records. Closing a log-viewing Terminal window
  does not stop these jobs. Logging out, restarting, or powering off the Mac does.

Reports include balanced accuracy, genuine false-positive rate, fake recall, AUC,
coverage, and unavailable predictions. DFD's strong fake-class imbalance makes
overall accuracy alone misleading. Named motion flags describe learned
associations with video labels; they do not prove a physiological cause.
The retained largest-face policy can miss a manipulation on a different person
in a multi-person video; paired inference records multi-face samples for diagnosis.
Audio alignment remains a separate optional check and is not retrained here.
