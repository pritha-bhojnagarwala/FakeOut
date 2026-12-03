# Incremental clip and mouth experiments (v7)

All five requested comparisons were completed locally. Production promotion was decided on development data before the already examined test datasets were replayed.

## Comparisons

1. Immutable retained global fusion plus a bounded frozen-v6-GRU correction, with zero correction included as a reference.
2. Fresh ImageNet-pretrained ResNet18 warmup on the repaired training partition, then frozen encoder versus joint last-block/GRU versus alternating last-block/GRU updates.
3. Joint raw versus eye/nose registered crops on the same valid observations; no lip anchors or synthesized frames.
4. Whole-source H264/360p augmentation versus the identical budget plus clean/degraded probability consistency.
5. LRW-pretrained ordered mouth frame features: capacity-matched pooled versus fresh TCN heads, plus adaptation of the last pretrained LRW temporal block.

The resource preflight chose batch size 8 and gradients through the final ResNet BasicBlock (layer4.1). Earlier warmup blocks are frozen and float16 cached activations are rounded identically at runtime. This resource supplement was fixed before any clip-model fitting.

## Data roles and limits

The repaired training partition contains 5,863 videos; 5,861 have eligible video clips. Only 48 Celeb-DF training videos remain after reserving the large calibration component. The calibration repair reserved an entire estimated identity/source component: 145 Celeb-DF videos (35 genuine, 110 fake) plus 122 linked LAV-DF genuine videos. No test or original-validation video entered training. The 1,024 calibration, 1,236 branch-selection, 1,190 fusion-fit and 754 audit videos have separate roles.
Legacy production branches previously saw some repaired development and audit groups. The frozen v6 GRU saw the newly reserved calibration groups, but its training excluded the audit. Its audit results were already examined in v6. The split repair cannot erase prior training exposure. Fresh v7 encoders/heads use only the repaired train partition. Estimated identities are not human-verified.
All three test datasets and the identity audit were already examined in earlier campaigns. These are diagnostic replays, not new independent confirmation. Missing evidence remains unavailable and is never counted as a correct result.

## Selected training epochs

| Candidate | Epoch | Branch-selection loss |
|---|---:|---:|
| frozen | 4 | 0.597659 |
| joint_raw | 1 | 0.606809 |
| alternating | 1 | 0.564884 |
| joint_aligned | 4 | 0.724260 |
| augmented | 1 | 0.745683 |
| consistent | 1 | 0.732833 |
| mouth_pooled | 6 | 0.599652 |
| mouth_tcn | 2 | 0.639456 |
| mouth_pretrained_tcn | 4 | 0.633250 |

## Fusion decision

Candidate eligible: **False**. Deployed: **False**.

Candidate selection used identity-component out-of-fold fusion-fit predictions. Calibration checked per-domain recall/FPR, ranking, balanced loss and uncertainty coverage/risk. The retained fusion was the exact fallback.

```json
{
  "operating_point_retains_recall_and_fpr": true,
  "lower_balanced_loss": false,
  "FF++_both_labels_calibrated": true,
  "FF++_ranking_retained": true,
  "FF++_secondary_ba_retained": true,
  "Celeb-DF_both_labels_calibrated": true,
  "Celeb-DF_ranking_retained": true,
  "Celeb-DF_secondary_ba_retained": true,
  "Celeb-DF_genuine_false_alarm_retained": true,
  "Celeb-DF_secondary_genuine_false_alarm_retained": true,
  "FF++_genuine_false_alarm_retained": true,
  "FF++_secondary_genuine_false_alarm_retained": false,
  "LAV-DF_genuine_false_alarm_retained": true,
  "LAV-DF_secondary_genuine_false_alarm_retained": true,
  "mean_domain_ba_improved": false,
  "uncertainty_risk_retained": true,
  "uncertainty_coverage_retained": true,
  "cv_loss_and_ranking_improved": false
}
```

## Locked diagnostic replay

| Dataset / model | Scorable / all | Accuracy | Balanced accuracy | Genuine FPR | Fake recall | AUC |
|---|---:|---:|---:|---:|---:|---:|
| celeb_replay / baseline | 100/100 | 86.00% | 88.05% | 6.25% | 82.35% | 97.38% |
| celeb_replay / selected | 100/100 | 86.00% | 88.05% | 6.25% | 82.35% | 97.38% |
| celeb_replay / research_candidate | 100/100 | 86.00% | 88.05% | 6.25% | 82.35% | 97.38% |
| dfd_replay / baseline | 3393/3424 | 53.11% | 67.36% | 14.61% | 49.32% | 77.98% |
| dfd_replay / selected | 3393/3424 | 53.11% | 67.36% | 14.61% | 49.32% | 77.98% |
| dfd_replay / research_candidate | 3393/3424 | 53.70% | 67.32% | 15.45% | 50.08% | 77.93% |
| ffpp_replay / baseline | 2000/2000 | 90.70% | 90.34% | 10.25% | 90.94% | 96.51% |
| ffpp_replay / selected | 2000/2000 | 90.70% | 90.34% | 10.25% | 90.94% | 96.51% |
| ffpp_replay / research_candidate | 2000/2000 | 90.90% | 90.38% | 10.50% | 91.25% | 96.52% |

Individual branch metrics, matched-coverage raw/registered comparisons, extra fake detections versus extra genuine false flags, source-group bootstrap differences, shuffle/repeat controls and all stress results are in `summary.json` and the evaluation reports.

## Interpretation limits

- Accuracy and false-positive rates are conditional on scorable inputs; coverage is reported separately.
- Frame-order sensitivity is a diagnostic, not proof that a classifier learned a specific physical forgery cue.
- The frozen LRW encoder contains a temporal 3D frontend. Pooling its features is not a purely static-image control. Cached-feature shuffling tests the added sequence head while preserving temporal context already encoded in those features.
- Mouth frames below 23 native Hz or with missing observations abstain. No interpolation creates observations.
- LRW pretraining is official, but the local eye-line mouth crop differs from upstream 68-landmark LipForensics; this is not a reproduction of that method.
- Source timestamps use frame index divided by nominal FPS, not exact variable-frame-rate presentation times.
- The repaired Celeb-DF calibration examples belong to one estimated identity/source component. The empirical threshold has limited independent-group support.
- The old four branch cards remain their actual branch scores. A learned correction, if eligible, changes only the top fusion score.
- Small bounded corrections have limited ability to fix highly confident inherited mistakes.
- New video corrections inspect two fixed two-second regions at 8 Hz. They can miss manipulations elsewhere in a long clip.
- Mouth classifiers use dominant-track video labels, not annotations proving a particular speech or facial movement is abnormal.
- A score is not a guaranteed probability. Authentic videos can be flagged; manipulated videos can be missed.
