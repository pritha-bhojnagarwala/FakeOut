# Spatial status and next milestone

## Working and verified

- YuNet full-frame detection, safe224 RGB crops, streaming one-second sampling,
  no-face handling, metadata, checksums, and source-frame timestamps.
- ResNet18 spatial embeddings (512 dimensions), binary head, frozen baseline,
  last-block fine-tuning, inference JSON, and video-level score averaging.
- Earlier custom Deepfakes/c23 experiments:160 development videos, followed by80
  fresh videos; selected fine-tuned model65/80 correct (81.25%), ROC-AUC.8825,
  six false positives and nine missed manipulations. This is not a general
  accuracy guarantee and is not a result for all FF++ methods.
- Entire core FF++ c23+c40 inventory:10,000 verified videos,176,742 prepared
  crops, source-pair splits6,000/2,000/2,000 videos, all related variants together.
- Full-data training running in the cloud. First epoch was a head warmup:
  validation balanced accuracy55.40625%, false-positive rate86.25%, ordinary
  accuracy80.4%, ROC-AUC.703275. High ordinary accuracy is misleading in the
  four-to-one fake/real validation set. The model is not ready to deploy.
- Mac continuation package preserves the epoch1 weights, optimizer, best state,
  split/protocol hashes and history. Portable CPU resume verified, MPS benchmark
  pending on the actual Mac. No Mac training has been launched from this chat.

## Remaining before the full spatial milestone is complete

1. Benchmark MPS and continue training on the chosen machine; retain reproducible
   device/batch-change provenance. Stop duplicate compute only after local launch
   is verified. Finish validation-based checkpoint selection and early stopping.
2. Select a threshold from validation, then perform one locked final evaluation.
   Report balanced accuracy, FPR, FNR, F1, ROC-AUC, confusion matrices, coverage,
   per-method and per-compression errors. The new final sources remain untouched.
3. Review false positives and missed fakes visually across independent videos;
   include multiple-face, occlusion, no-face, hands-only, and corrupted clips.
   Additional diagnostics during training must use development sources only.
4. Plot the completed run's loss/validation history and held-out ROC/error
   summaries; document uncertainty and domain limitations. Any later tuning
   requires validation evidence, not adapting to the final test results.
5. Verify the chosen full-data checkpoint in full-video inference, score pooling,
   no-face abstention, timestamps, and reload behavior. Run local MPS checks.
6. Add spatial explanation visualization, such as Grad-CAM, for actual analyzed
   frames. Grad-CAM is not a causal proof of a manipulation. Calibration is needed
   before displaying a score as a probability; otherwise retain honest labels.

## Next work from both supplied documents

The main master plan, Week5 and Branch2, next calls for tracked face sequences,
CNN embeddings, a small GRU/LSTM and comparison with spatial score averaging.
Tracking, chronological ordering, missing detections and identity-switch checks
are prerequisites. The current one-second largest-face crops are not facial
tracks and cannot simply be stacked into a temporal dataset.

The required-output supplement, section13, places an initial upload/playback/
spatial-result interface after structured spatial inference and before temporal
analysis. That small interface is the current verified development checkpoint.
It uses the earlier evaluated spatial checkpoint while the larger run trains;
it does not invent temporal/frequency/motion evidence. This does not complete
the four-branch application. Next model work remains tracking and temporal data.

The user additionally requested broader spatial stress testing before advancing
the model work. Those tests are being prepared independently of the full-data
training process and must not consume its held-out final sources.

No new commits or pushes are authorized by these steps.
