# FAKEOUT — REQUIRED FINAL APPLICATION AND OUTPUT SPECIFICATION

These instructions supplement the complete FakeOut master plan.

## 1. Final Product Objective

FakeOut must ultimately provide a user-facing application that accepts a video, analyzes its facial content using the four-branch deepfake detection architecture, and presents an interpretable forensic analysis.

The final application must do more than return a binary classification.

Its purpose is to help a user understand:

- Whether the video is predicted to be authentic or manipulated.
- How confident the trained system is in that prediction.
- Which types of evidence contributed to the decision.
- Which moments in the video are most suspicious.
- Which facial regions or motion patterns the system analyzed.
- What limitations affect the reliability of the result.

The interface should look and behave like an accessible video-forensics tool rather than a basic machine-learning demonstration.

## 2. Required Main Application Workflow

The user workflow must be:

**Upload video → Preprocess → Analyze through four branches → Fuse predictions → Inspect suspicious segments → Visualize evidence → Generate report**

Each stage must be implemented and verified incrementally.

The user-facing application should remain separate from model training scripts.

Do not build the interface before basic model inference works, but design inference outputs so they can later be consumed by the interface without major rewrites.

## 3. Video Input

The application should allow users to upload a supported video file.

It should:

1. Validate file type and readability.
2. Display basic metadata such as duration, resolution, and FPS.
3. Show the uploaded video with playback controls.
4. Extract frames and faces using the validated preprocessing pipeline.
5. Indicate processing progress.
6. Handle corrupted files, unsupported formats, and videos without detectable faces.

The application must not force a real/fake prediction if there is insufficient usable evidence.

## 4. Final Prediction

Display a clear video-level result:

- Predicted authentic or manipulated.
- Manipulation probability or appropriately calibrated confidence estimate.
- Decision threshold, where relevant.
- An inconclusive outcome when the evidence is insufficient or unreliable.

Do not treat a neural-network probability as proof that a video is manipulated.

Distinguish uncalibrated model scores from calibrated probabilities.

If the model has not been calibrated, describe the output accordingly.

## 5. Four-Branch Analysis Results

Display evidence from each of FakeOut's four branches.

### Spatial analysis

Show the spatial model's score and, where supported, Grad-CAM or another suitable visualization highlighting influential image regions.

### Temporal analysis

Show a temporal score and a visualization of how suspiciousness changes throughout the video.

Identify intervals containing potentially inconsistent facial appearance.

### Frequency analysis

Show a frequency-branch score alongside useful FFT/DCT visualizations.

Explain that unusual frequency patterns are supporting evidence, not definitive proof of manipulation.

### Motion/forensic analysis

Show motion-related evidence using optical flow, facial landmarks, geometry plots, or other implemented features.

Avoid making unsupported claims about biological or physical impossibility.

### Score comparability

Do not assume independent branch scores are directly comparable.

Document how each score is produced, calibrated, and interpreted.

If a branch fails or lacks sufficient evidence, indicate that it is unavailable rather than assigning a misleading score.

## 6. Suspicious Video Timeline

The application must include an interactive timeline associated with the uploaded video.

The timeline should:

- Display the video's duration.
- Highlight intervals identified as potentially suspicious.
- Show relevant timestamps.
- Allow the user to navigate to highlighted sections.
- Display segment-level scores where supported.
- Clearly distinguish sampled or analyzed intervals from frames that were never analyzed.

Clicking a suspicious interval should seek the video to that location and display associated analysis.

Do not invent frame-level precision when the model operates on longer temporal windows or sparsely sampled frames.

## 7. Frame Inspection

Users should be able to inspect selected frames or short segments.

For supported analysis outputs, display:

- The original video frame.
- Detected facial regions.
- Cropped facial images.
- Spatial explanation heatmaps.
- Frequency visualizations.
- Motion or landmark overlays.
- Relevant model scores.

Visualizations should correspond to the actual frame or segment being inspected.

Do not display generic reference images as if they are evidence from the uploaded video.

If the video contains multiple faces, associate results with the correct facial track wherever technically possible.

## 8. Explainable Evidence

Provide a concise explanation summarizing what the models observed.

For example, the interface may report that a segment received relatively high spatial and temporal anomaly scores, along with the relevant timestamps.

However:

- Do not invent model observations.
- Do not claim an artifact is present unless supported by the computation.
- Do not interpret Grad-CAM as a definitive causal explanation.
- Do not claim a frequency anomaly proves that a video is fake.
- Do not equate a high prediction score with certainty.

Separate actual measurements from model-generated interpretations.

## 9. Downloadable Forensic Report

The application should generate a downloadable analysis report.

The report should contain:

1. Video metadata.
2. Overall real/fake prediction.
3. Confidence or model score.
4. Four-branch results, including unavailable branches.
5. Suspicious timestamps or intervals.
6. Selected supporting visualizations.
7. Description of the analysis methods.
8. Relevant model and configuration versions.
9. Limitations and uncertainty.
10. A clear statement that automated detection is not definitive authentication.

A PDF report is preferred for human-readable presentation. Structured JSON output may additionally support reproducibility and programmatic analysis.

Report creation must be tested independently of model inference.

## 10. Required Inference Output Structure

Design the internal prediction pipeline to return structured results rather than simply printing a label.

A conceptual result should support fields such as:

- Video identifier and metadata.
- Processing status.
- Model version.
- Overall prediction.
- Overall score.
- Individual branch scores.
- Per-frame or per-segment results.
- Suspicious intervals.
- Facial track references.
- Paths or references to generated visualizations.
- Warnings.
- Limitations.

Define a stable, documented schema when the inference pipeline is ready.

Do not introduce a large API framework merely to store these results.

The interface, visualizations, and downloadable reports should consume the same inference data to avoid inconsistencies.

## 11. Interface and Visual Design

The final application should have a clean, professional, technically informative design.

Prioritize:

- Readable prediction results.
- An interactive video timeline.
- Useful rather than decorative visualizations.
- Clear distinctions between authentic, manipulated, and inconclusive results.
- Simple navigation between frames and analysis branches.
- Accessible explanations for non-expert users.
- Responsive handling of processing and error states.

The interface should not overwhelm users with raw ML outputs without explaining their meaning.

Choose an appropriate implementation framework when the core models and inference pipeline are sufficiently mature.

Do not assume the application must be built using a particular framework before comparing options.

## 12. Required Verification

Test the final application using:

- A video with authentic facial content.
- A manipulated facial video.
- A video containing multiple people.
- A video containing no faces.
- An invalid or corrupted file.
- A video with partial detection failures.

Verify:

- The displayed result matches the inference output.
- Scores correspond to the correct branches.
- Suspicious timestamps refer to the correct moments.
- Video seeking works.
- Visualizations correspond to the selected frames.
- Reports contain the same information displayed in the interface.
- Missing evidence is handled honestly.
- No-face inputs do not produce fabricated facial predictions.

Do not use hardcoded scores or placeholder analyses in the final working application.

Mock data may be used during interface development only when clearly labeled as mock data.

## 13. Development Priority

The application is a required final deliverable, but it should be developed progressively.

Recommended order:

1. Reliable preprocessing.
2. Spatial model and working video-level inference.
3. Structured prediction output.
4. Initial interface with video upload, playback, and spatial result.
5. Temporal analysis and timeline.
6. Frequency analysis and visualization.
7. Motion/forensic analysis and overlays.
8. Feature fusion.
9. Complete branch-level results.
10. Downloadable report.
11. End-to-end testing and final polish.

The interface should evolve alongside the models rather than being built entirely at the end.

If time becomes limited, prioritize a fully functioning and validated interface connected to the models actually implemented. Do not fabricate results for incomplete branches.

## 14. Git and Workflow Restrictions

All existing restrictions continue to apply.

Never commit or push without my explicit permission.

Work one verified step at a time.

Explain implementation choices.

Do not automatically build the full interface immediately after reading these instructions.

The current immediate task remains face detector validation. The application requirements should guide later architecture and output design.
