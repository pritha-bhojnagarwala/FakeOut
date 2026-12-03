# Seven follow-up comparisons

This campaign tests all five model improvements and the two additional
evaluation changes requested after the v5 results. Outputs and resumable
checkpoints are in `runs/experiments_v6`; `status.json` is the current stage
and `progress.log` contains training and evaluation progress. No open Terminal
window is required. The existing website model stays available throughout.

1. Fresh ImageNet ResNet18 control versus self-blending supervision. Only
   layer4 and the head are trained, with frozen normalization statistics and
   fresh optimizers. The new augmentation uses YuNet-derived face masks,
   elastic/source transforms and shared label-independent processing. It is
   SBI-inspired, not a reproduction of the published SBI implementation. The
   earlier v2 blend experiment remains a historical reference.
2. CLIP ViT-B/32 with frozen linear and nonlinear probes, plus actual limited
   image-encoder adaptation: its final pretrained projection and normalization
   weights are trained while the transformer remains frozen. Pre-normalization
   token caching is checked against the original frozen embedding. The MLP
   control itself does not update the encoder. Public upstream pretraining
   overlap cannot be ruled out. The additional comparison is locked in
   `heads/projection/protocol.json` before fitting.
3. Matched dense appearance, differences-only, and appearance-plus-difference
   GRUs. The joint model includes a feature-view consistency objective. Actual
   frame-order/repeated-frame controls are reported separately. That objective
   is not itself proof of forgery-specific motion learning.
4. A new local residual CNN versus the existing spectral contribution and
   removal of frequency evidence. Fusion variants are refit, not merely
   reweighted after looking at test results.
5. Fusion models selected on identity-component cross-validation, penalizing
   false alarms above a predefined 5% validation target. One global cutoff is
   fitted on clean calibration videos. Missing calibration domains block
   automatic promotion. The target is not a guarantee on other datasets.
6. Full source videos are re-encoded before YuNet detection and tracking:
   360p H264 CRF32, blurred 240p CRF38, and 15-fps 360p CRF32, with clean
   controls. Videos retain their full duration. Detection/track coverage and
   unavailable cases are reported. This evaluates fresh visual branches;
   cached clean legacy motion/frequency scores are not reused on corruptions.
7. Genuine-source SFace embedding screening and four omitted-manipulation
   CLIP refits. Existing source groups always stay together. Original
   validation never moves into training; linked training identities are
   purged, and another 15% of eligible original-training identity components
   are reserved for an audit that cannot affect choices.

Identity groups are estimated, without identity names or external lookups.
They can miss matches or merge different people. Human-verified identity
labels are unavailable, so this is an identity-screened experiment, not a
guarantee of perfect identity separation. Initial screening leaves 6,130
training videos, 1,236 branch-selection videos, 1,190 fusion-fit videos,
757 calibration videos and 754 audit videos; 1,659 are excluded from training.
No exact crop hashes overlap the active partitions.

Linked Celeb-DF groups cannot populate every validation stage: calibration
contains no Celeb-DF videos, and the audit currently covers FF++ and genuine
LAV-DF. The campaign preserves the grouping and reports that gap. It does not
silently use another partition to fill the missing calibration domain.

Fresh branch fitting never imports previous FakeOut weights or optimizers.
Legacy frequency/motion and the live fusion remain contaminated historical
references on these identity-screened roles because their parents already
used the old data. Fresh-only fusion comparisons are included explicitly.
Previously examined FF++, Celeb-DF and DFD tests are diagnostic replays after
all choices are frozen, not new independent confirmation. No commit or push
is authorized.

Sources: [SBI](https://openaccess.thecvf.com/content/CVPR2022/html/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.html),
[OpenCLIP](https://github.com/mlfoundations/open_clip),
[OpenCV SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface).
Downloaded weight URLs, revisions and hashes are recorded in `assets/provenance.json`.

## Completed outcomes

All seven comparisons, the 754-video reserved identity audit, and all 5,524
previously examined diagnostic videos (2,000 FF++, 100 Celeb-DF and 3,424 DFD)
are complete. The [full results](../runs/experiments_v6/summary.md) include
paired source-group confidence intervals, coverage, false alarms and the
additional detections and false flags caused by residual evidence.

The natural ImageNet control beat the SBI-inspired variant. The frozen CLIP
MLP beat the linear probe and actual projection/normalization fine-tuning.
The joint appearance/difference contrastive GRU had the best temporal
development loss and improved reserved-audit balanced accuracy from 70.10%
to 71.54% versus appearance alone. Shuffling frame order barely affected its
selection score, so this does not establish strong forgery-specific motion
learning. The local residual classifier remained weak on its own.

The selected research fusion failed validation and remains undeployed. Its
forced-decision diagnostic accuracy was 69.00% FF++, 82.00% Celeb-DF and
33.76% DFD; the retained live model scores 90.70%, 86.00% and 53.11%,
respectively. DFD coverage differs: the candidate scores all 3,424 inputs,
whereas the baseline scores 3,393. Paired comparisons therefore also report
the same 3,393 scorable videos; the new model still has lower balanced accuracy.
Lower false alarms came with substantially lower fake detection. None of the
test results changed the frozen deployment choice.

In the 48-video stress subset, faces and contiguous tracks stayed detectable
under all tested transforms. Classification still deteriorated after
compression and blur. This separates lost visual evidence from failed face
detection and remains a limitation of these candidates.

All 11 new campaign software checks passed, along with native MPS training,
actual CLIP-projection updates, cached/runtime prediction parity and frozen
weight/source audits. Original model files were preserved. The website retains
experiments_v5 and its existing uncertainty policy. No commit or push occurred.
