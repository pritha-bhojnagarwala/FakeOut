# Lip–audio timing classifier

This experiment uses genuine speech from the official LAV-DF archive supplied
through the user's Google Drive link. The original train/dev/test assignments
are preserved. Every derived offset stays with its original clip and split.
Related manipulated videos refer to originals in the same official split.
The test videos were kept compressed through model selection. The subsequent
frozen final timing evaluation uses all 6,906 genuine official test clips,
with an independent selection lock in `runs/lip_audio_final_test_v1`.

## Training target

The target is timing mismatch. Training uses the genuine audio/video alignment
and controlled audio offsets of -0.8, -0.6, -0.4, -0.2, +0.2, +0.4, +0.6 and
+0.8 seconds. These labels do not imply that a generally manipulated clip must
have a timing mismatch. Generated speech and manipulated lips can remain aligned.

Landmarks are sampled at 10 Hz from the dominant face track. Windows last up
to three seconds, require at least 20 usable samples and retain 0.8 seconds of
audio context on each side. Mouth variation and audio activity are required.
No zero-padding is used to generate shifted examples.

Nineteen features summarize mouth/audio correlations at offsets from -0.5 to
+0.5 seconds, audio RMS statistics and mouth-opening statistics. The features
measure energy/mouth co-variation and do not recognize phonemes or speech content.

A logistic baseline and three fixed alternative heads use balanced loss mass for
aligned and shifted examples. Clips receive equal mass within each target class. Development
thresholds target a 10% false-positive rate on genuine aligned examples. Clip-level
scores average window scores. Window thresholds are selected separately.

The selected head is a histogram gradient boosting classifier with 150 iterations,
15 leaves, minimum 100 samples per leaf, learning rate 0.1 and L2 penalty 10.
Five derived correlation features augment the original nineteen. The three
alternative heads were compared using balanced development clip-level binary
cross-entropy. The 15-leaf head has the lowest loss, 0.6218, versus 0.6238 for
seven leaves and 0.6403 for engineered logistic regression.

## Development results

Extraction processed all 29,525 genuine train/dev inputs without errors. Quality
gates retained 19,879 training clips and 7,663 development clips. Each retained
development clip contributes one aligned example and eight controlled offsets.
These 68,967 cases are related variants of 7,663 clips, not independent videos.

At a threshold of 0.6538247658, the selected model flags 766 of 7,663 aligned
examples (9.996% false positives) and detects 14,503 of 61,304 shifted examples
(23.66% recall, 76.34% miss rate). Balanced accuracy is 56.83% and ROC AUC is
0.7139. The original logistic baseline detects 21.04% at the same false-positive
rate. Detection remains weak: recall ranges from 20.85% to 28.96% across offsets,
with the best recall at +0.2 seconds. The correlation features span only +/-0.5
seconds, limiting their ability to characterize larger offsets. Model scores
are uncalibrated and are not probabilities that a video is manipulated.

Audio-only and mouth-only logistic controls have development AUCs of 0.5028 and
0.5000. This supports the role of relative timing in the logistic baseline,
without establishing that the boosted head is immune to all audio shortcuts.
No LAV-DF test examples were used to select these models. The subsequent final
test keeps the selected head and development thresholds fixed; its results
are stored separately in `runs/lip_audio_final_test_v1/report.json` when complete.

For a controlled comparison, training and development windows must have usable
signals at every generated offset. Inference can use windows with usable signals
at the observed alignment. Reported controlled-offset metrics apply to the
common usable development windows and are not general deepfake accuracy.

## Data and provenance

All 24 split ZIP parts are downloaded with resumable transfers and recorded SHA256
checksums. The split archive reader avoids creating a second concatenated archive.
Individual extracted speech clips are checked against ZIP CRCs. Metadata hashes,
extractor hashes and per-clip source hashes are recorded in the experiment.

The selected input has 21,254 genuine training clips and 8,271 genuine development
clips. The archive contains all 136,304 LAV-DF videos, but preparation extracts
only genuine train/dev clips for model development. The separately locked final
evaluation extracts the genuine test clips after selection is complete.

The dataset and its terms are published by the authors at
https://github.com/ControlNet/LAV-DF . The shared archive is for non-commercial
research and educational use under the dataset's terms.

## Commands

Use the project virtual environment. Downloading requires gdown 6.5.2.

1. Run python -m src.download_lavdf after creating data/lavdf/drive_inventory.json.
2. Run python -m src.prepare_lavdf_audio to verify archives and extract speech clips.
3. Run python -m src.train_lip_audio --output runs/lip_audio_v1 --workers 6.
4. Run python -m src.train_lip_audio_classifier --features runs/lip_audio_v1 --output runs/lip_audio_heads_v1.

Progress is streamed to runs/lip_audio_v1/progress.log. Per-clip feature records
support resuming incomplete extraction. The run saves model.json and report.json.
The selected head and weights are in runs/lip_audio_heads_v1. This directory also
contains the frozen source snapshot, provenance and demo verification results.

The optional timing check is reported separately from the nine visual motion
classifiers. Fusion training will need genuine and manipulated examples with
comparable audio availability, so availability cannot become a label shortcut.
The demo launcher enables the selected timing head. Its named result does not
contribute to the visual-motion aggregate or the spatial-led main verdict.

## Frozen final timing results — 26 November 2026

All 6,906 genuine official test clips were processed without failures.
6,398 clips (92.64%) have usable common windows at every predefined offset.
The fixed threshold is 0.6538247658. Across 57,582 clip/offset
examples (6,398 matched and 51,184 shifted), matched false positives are
584/6,398 (9.13%) and shifted recall is
12,607/51,184 (24.63%). Balanced accuracy is 57.75%
and ROC AUC is 0.7255. Recall varies from 21.23% to 30.31% across
the eight offsets. Eight variants of a clip are correlated; these are not
51,184 independent manipulated videos.

No weights or thresholds were fitted on test data. The selected model and
extractor hashes were verified before and after evaluation, every archive
part was checked against its recorded SHA256, extracted members passed ZIP
CRC checks, and every feature record retains a source-video hash.
The score remains a weak optional timing check, outside visual motion and
the main verdict. The test does not validate general synthetic-speech or
phoneme-level lip-sync detection.

Report: `runs/lip_audio_final_test_v1/report.json`.
Lock: `runs/lip_audio_final_test_v1/selection_lock.json`.
