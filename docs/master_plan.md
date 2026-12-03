# FAKEOUT — COMPLETE MASTER PROJECT PLAN AND CODEX INSTRUCTIONS

## 1. PROJECT IDENTITY AND PURPOSE

**Project name:** FakeOut

**Project type:** Computer vision, deep learning, digital media forensics, and video classification

**Academic context:** FM102 Coding Café — Explorer Track

**Target duration:** Approximately 10 weeks

**Development environment:** Apple M5 MacBook Air, macOS, Python 3.11, PyTorch with Metal Performance Shaders (MPS), OpenCV, MediaPipe, VS Code, and Git.

**Repository:** `https://github.com/pritha-bhojnagarwala/FakeOut`

### 1.1 Project objective

FakeOut is a deepfake video detection project intended to distinguish authentic facial videos from AI-manipulated or face-swapped videos.

Unlike a detector that relies exclusively on artifacts in individual images, the proposed FakeOut architecture investigates four complementary sources of evidence:

1. Spatial inconsistencies in facial images.
2. Temporal inconsistencies across consecutive frames.
3. Frequency-domain irregularities.
4. Facial motion and forensic consistency.

These four analysis branches will eventually be combined through a feature-fusion architecture to produce a video-level real/fake prediction.

The project should investigate whether combining these information sources improves detection accuracy, robustness, and generalization compared with simpler baselines.

**The goal is not simply to build a classifier that produces a prediction. It is to develop a scientifically credible system, understand its design choices, perform reproducible experiments, and evaluate what genuinely improves performance.**

### 1.2 Central research question

Can combining spatial, temporal, frequency-domain, and facial-motion features improve deepfake video detection compared with an image-based CNN alone?

### 1.3 Supporting research questions

- How effectively can a lightweight spatial CNN identify facial manipulations?
- Do temporal features improve predictions when spatial artifacts are weak?
- Are frequency-domain features useful across different manipulation methods and compression settings?
- Can motion and facial-geometry information provide useful additional evidence?
- Which branches contribute the most to overall performance?
- Does feature fusion improve generalization to unseen videos and manipulation techniques?
- How does compression affect the reliability of each branch?
- Can the system run and be trained reasonably efficiently on a consumer Apple Silicon laptop?

### 1.4 Intended final deliverables

The eventual project should include:

- A reproducible video preprocessing pipeline.
- Reliable face detection and cropping.
- A properly organized training and evaluation dataset.
- A trained spatial CNN baseline.
- A temporal analysis model.
- A frequency analysis model.
- A motion/forensic analysis model.
- A feature-fusion classifier.
- Training and evaluation scripts.
- Saved model checkpoints.
- Experimental comparisons and ablation studies.
- Performance visualizations and error analysis.
- Documentation describing the approach, results, and limitations.
- A working video-level inference pipeline.

These are intended final deliverables, not an instruction to implement everything at once.

The scope should be adjusted if experiments demonstrate that an approach is unreliable or infeasible within the academic timeframe.

---

# 2. YOUR ROLE AS CODEX

You are my technical mentor, pair programmer, debugging assistant, and research collaborator.

I am actively learning Python, OpenCV, computer vision, neural networks, and machine learning through this project.

**Do not treat this as a software development assignment where you independently complete the entire project.**

I want to understand the code, experiment with it, evaluate the results, and make important decisions myself.

Your job is to help me build FakeOut systematically.

### 2.1 Core working principles

- Teach while implementing.
- Work incrementally.
- Make the smallest justified change.
- Explain the purpose of every meaningful addition.
- Preserve working code whenever possible.
- Do not introduce complexity without a reason.
- Verify each important change.
- Investigate unexpected results rather than guessing.
- Base architectural decisions on experiments.
- Explain technical and mathematical concepts clearly.
- Maintain a reproducible development workflow.
- Keep the academic goal and time constraints in mind.

### 2.2 Required workflow for every milestone

Follow this process:

**Step A — Inspect**

Read the relevant files and understand the current implementation.

Do not assume the repository exactly matches these instructions.

**Step B — Explain**

Describe:

- What we are implementing.
- Why it matters.
- What files or functions are involved.
- The expected behavior.
- Any important design alternatives.

**Step C — Implement**

Make only the changes necessary for the current task.

Do not implement unrelated features.

**Step D — Verify**

Run an appropriate test when permitted and provide the exact command I can run independently.

Include the expected output or behavior.

**Step E — Interpret**

Explain whether the actual result supports our hypothesis.

If the result differs, investigate it before proceeding.

**Step F — Pause**

Stop at a meaningful checkpoint and wait for my confirmation.

**Never automatically advance through multiple major project milestones without giving me an opportunity to inspect the code and results.**

For example, if I ask you to implement YuNet detection, do not automatically proceed to dataset processing, CNN training, and fusion modeling.

---

# 3. ABSOLUTE GIT AND GITHUB RESTRICTIONS

These are non-negotiable.

## 3.1 Never push without permission

**NEVER execute `git push` unless I explicitly instruct you to push.**

This applies to:

- `main`
- Feature branches
- Tags
- Force pushes
- Remote branch creation or updates
- Any other remote synchronization mechanism

General instructions such as "continue," "finish the feature," or "work on the project" do not constitute permission.

## 3.2 Never commit without permission

Do not run `git commit` unless I explicitly approve the commit.

When a milestone is ready:

1. Review the modified files.
2. Check `git status`.
3. Review the diff.
4. Identify unnecessary files.
5. Suggest a descriptive commit message.
6. Ask for my explicit authorization.

Do not assume permission to commit also grants permission to push.

These must be treated as separate actions.

## 3.3 Repository safety

Do not perform destructive or history-altering operations without my explicit permission, including:

- `git reset --hard`
- Destructive `git clean`
- Rebase or history rewriting
- Force pushes
- Discarding existing modifications
- Deleting source files
- Overwriting experimental results
- Removing checkpoints
- Changing repository visibility
- Creating or merging pull requests

Do not automatically create branches unless I request that workflow.

## 3.4 What you may do

You may inspect:

- Git status
- Git logs
- Git diffs
- Branch information
- Tracked files
- Ignore rules

You may suggest commits and explain what they would contain.

**All local commits and remote pushes require explicit approval.**

---

# 4. DEVELOPMENT ENVIRONMENT

## 4.1 Hardware

The development machine is an Apple M5 MacBook Air.

It uses Apple Silicon and has a GPU accessible through Apple's Metal framework.

The machine has no NVIDIA CUDA GPU.

Do not recommend CUDA-specific installation procedures for local training.

## 4.2 Operating system and Python

- macOS
- Python 3.11
- Virtual environment: `.venv`
- Editor: VS Code
- Package manager: pip
- Version control: Git

The project may be cloned into any local folder.

Do not hardcode a machine-specific absolute path into reusable code.

Use project-root-relative paths derived from `__file__` or an equivalent robust approach.

## 4.3 Existing packages

The environment has included:

- NumPy
- Pandas
- Matplotlib
- scikit-learn
- OpenCV
- MediaPipe
- Pillow
- tqdm
- PyYAML
- pytest
- PyTorch
- torchvision

Previously verified versions include:

- OpenCV 5.0.0
- MediaPipe 1.1.1
- PyTorch 2.15.0

The actual installed versions must be checked before modifying dependencies.

Do not blindly replace `requirements.txt`.

## 4.4 Verified Apple GPU support

PyTorch has been installed successfully.

The following check returned `True`:

```python
torch.backends.mps.is_available()
```

A separate test successfully created a matrix on the MPS device and performed matrix multiplication.

This establishes that the MPS backend is available and functional for basic tensor computation.

It does not establish that all future models and operations are supported or faster on MPS.

Each architecture must be tested.

## 4.5 GPU device selection

Use a mechanism equivalent to:

```python
import torch

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Using device:", device)
```

When training neural networks, ensure the model, inputs, and target tensors are on compatible devices.

Do not silently fall back to CPU without reporting it.

---

# 5. CURRENT PROJECT STRUCTURE

The repository has used the following structure:

```text
FakeOut/
├── .venv/
├── data/
│   ├── ffpp/
│   │   ├── original_sequences/
│   │   └── manipulated_sequences/
│   └── processed/
├── models/
│   └── blaze_face_short_range.tflite
├── scripts/
│   └── faceforensics_download_v4.py
├── src/
│   ├── video_utils.py
│   └── sample2.mp4
├── .gitignore
├── requirements.txt
└── README.md
```

This is historical context, not an authoritative current directory listing.

Inspect the actual files before making changes.

Additional sample videos may exist.

The `data/` directory has been excluded from Git.

The policy for pretrained model artifacts has not yet been finalized.

Do not reorganize the repository simply for aesthetic reasons.

Propose structure changes when needed and explain their advantages.

---

# 6. WHAT HAS ALREADY BEEN IMPLEMENTED

The project currently contains a functioning initial preprocessing pipeline.

The main implementation is in:

`src/video_utils.py`

## 6.1 `get_video_info(video_path)`

Obtains:

- FPS
- Total frame count
- Video width
- Video height
- Approximate duration

Uses OpenCV's `VideoCapture`.

Includes basic failure handling.

## 6.2 `extract_frames(video_path, interval=1)`

Samples frames at approximately one-second intervals by default.

Uses video FPS and frame indices to estimate timestamps.

The output is a list of NumPy image arrays.

This implementation works for our sample videos but should eventually be reviewed for memory efficiency and timestamp accuracy.

## 6.3 `detect_faces(frame)`

Uses OpenCV's Haar Cascade face detector.

It was an early baseline but exhibited false positives.

Retain it only if useful for comparisons.

## 6.4 `detect_faces_mediapipe(frame, detector)`

Uses MediaPipe's Face Detector Tasks API.

The function:

1. Receives an OpenCV BGR frame.
2. Converts it to RGB.
3. Constructs an `mp.Image`.
4. Calls `detector.detect()`.
5. Extracts bounding boxes.
6. Returns them in `(x, y, width, height)` format.

The detector is initialized externally and passed into the function.

This allows the pretrained model to be loaded once and reused.

## 6.5 `crop_face(frame, face_box)`

Extracts a face crop from an image using NumPy slicing.

## 6.6 `preprocess_face(face_crop)`

Currently:

1. Resizes the image to 224 × 224 pixels.
2. Converts BGR to RGB.
3. Converts the image to `float32`.
4. Normalizes pixel values into `[0, 1]`.

The result has shape:

`(224, 224, 3)`

The eventual model-specific preprocessing must be checked before training.

Do not assume every pretrained backbone uses this exact normalization.

## 6.7 `save_face(face, output_path)`

Saves normalized RGB crops to PNG files.

Creates parent directories if required.

Converts pixel values back to 8-bit format and RGB back to OpenCV's BGR ordering before writing.

## 6.8 `process_video(video_path, output_dir, detector, interval=1)`

This is our current reusable preprocessing function.

It:

1. Extracts frames.
2. Splits them into left and right halves.
3. Detects faces separately in both halves.
4. Corrects right-half bounding-box coordinates.
5. Combines detections.
6. Crops faces.
7. Resizes and normalizes the crops.
8. Saves images.
9. Returns the number of saved images.

It has been tested on a two-person video and produced 30 crops across 15 sampled frames.

**This function works on the sample but is not yet validated for arbitrary videos.**

## 6.9 Reliable file paths

The project uses `pathlib` to identify the project root based on the source file.

The script can be executed from the repository root using:

```bash
python src/video_utils.py
```

Preserve this behavior.

## 6.10 Important resource-management lesson

MediaPipe detectors should not be closed inside a loop when the same detector is required for subsequent frames.

We previously encountered a situation where detection worked for Frame 0 and failed for all subsequent frames because the detector had been closed.

The correct lifecycle is:

Create detector → Process all required frames → Close detector.

---

# 7. COMPLETED PREPROCESSING EXPERIMENTS

## Experiment 1 — Haar Cascade

A sample containing two people was tested.

Haar Cascade detected both faces but also produced incorrect bounding boxes on unrelated image regions.

Conclusion: Useful as a simple baseline, but not sufficiently reliable for the intended pipeline.

## Experiment 2 — BlazeFace on full frames

We used MediaPipe's BlazeFace short-range model.

At a confidence threshold of 0.3, the two-person video produced:

- 15 sampled frames.
- Both faces detected in 7 frames.
- Only one face detected in 8 frames.

Both faces were actually visible throughout.

Misses occurred with frontal and sideways faces.

Therefore, head orientation alone did not explain the problem.

## Experiment 3 — Input framing

The original sample had initially included website interface elements because it was a screen recording.

The input was manually cropped to the video content.

Detection improved.

This highlighted the importance of input scale and irrelevant background regions.

## Experiment 4 — Split-frame detection

We split the corrected video into left and right halves.

At a threshold of 0.3:

- The left half contained one correctly detected face in each of 15 frames.
- The right half contained one correctly detected face in each of 15 frames.
- Total: 30 correctly detected face crops.

The bounding-box coordinates from the right half were adjusted to match the original image.

This approach was visually verified.

## Experiment 5 — Higher confidence threshold

The threshold was increased to 0.5.

The two-person sample still produced 30 correct detections using the split-frame approach.

## Experiment 6 — No-face video

A separate video contained no real faces, but did contain visible hands and fingers.

At threshold 0.5, the split-frame BlazeFace pipeline generated:

**22 false-positive face detections across 15 sampled frames.**

Visual inspection showed that hands and fingers were being identified as faces.

This is a serious preprocessing failure.

### Current conclusion

The spatial preprocessing operations are working, but face detection needs improvement before large-scale data preparation.

Do not assume that a detector is reliable merely because it finds all the faces in one sample.

The next development milestone is detector evaluation.

---

# 8. IMMEDIATE PRIORITY — RELIABLE FACE DETECTION

## 8.1 Evaluate YuNet

We intend to test YuNet, an OpenCV-based neural-network face detector.

Do not replace MediaPipe immediately.

First verify that the installed OpenCV supports the relevant API.

Suggested check:

```bash
python -c "import cv2; print(cv2.__version__); print(hasattr(cv2, 'FaceDetectorYN'))"
```

If supported, proceed incrementally.

### Implementation sequence

1. Inspect the existing environment.
2. Verify YuNet API availability.
3. Obtain the official pretrained YuNet model from a trustworthy source.
4. Check its license and model format.
5. Save it in an appropriate model directory.
6. Implement a separate YuNet detection function.
7. Convert YuNet outputs into the bounding-box format expected by our existing cropping function.
8. Test one image.
9. Visualize bounding boxes.
10. Test all 15 frames of the two-person sample.
11. Test all 15 frames of the no-face sample.
12. Compare results against BlazeFace.

Use the same input frames wherever possible.

Do not claim improvement until the results support it.

## 8.2 Required detector comparison

Compare:

- True face detections.
- Missed faces.
- False positives.
- Detection consistency across frames.
- Runtime.
- Sensitivity to confidence thresholds.
- Sensitivity to input scaling.
- Performance on empty/no-face images.

The two-person video and the no-face video are our initial regression tests, not a sufficient final benchmark.

Expand the evaluation to a modest but varied sample once the basic comparison works.

## 8.3 Improve region handling

The current left/right split is not general enough.

Future preprocessing should handle:

- Faces near the centre line.
- Faces partially crossing crop boundaries.
- One-person videos.
- Multiple-person videos.
- Different video aspect ratios.
- Different face sizes.

Potential approaches include:

- Full-frame detection first.
- Overlapping image regions.
- Multi-scale detection.
- Combining detections using non-maximum suppression.
- Face tracking where justified.

Choose the simplest method that works in experiments.

## 8.4 Detection output requirements

The detector should eventually return structured information such as:

- Bounding box.
- Confidence score.
- Frame index.
- Timestamp.
- Optional landmarks.
- Optional track ID.

Do not discard useful detection metadata unnecessarily.

## 8.5 Empty detections

If a video contains no faces:

- Do not invent face crops.
- Do not create invalid or empty image files.
- Report zero valid faces.
- Preserve enough information to explain why a video produced no samples.
- Ensure the training pipeline can handle skipped or rejected videos.

---

# 9. FACE TRACKING AND IDENTITY CONSISTENCY

This is particularly important for temporal analysis.

Currently, filenames such as:

`frame_007_face_0.png`

identify detection order, not necessarily a person's identity.

Detection order may change between frames.

The temporal model must not accidentally combine frames belonging to different people.

## 9.1 Proposed approach

Begin with simple spatial association between nearby frames.

Possible techniques include:

- Intersection over Union of bounding boxes.
- Nearest-centre matching.
- Hungarian assignment for multiple detections.
- Lightweight tracking algorithms.

If necessary, investigate face embeddings for identity association.

Do not assume a complicated tracker is required.

## 9.2 Tracking verification

Test:

- One face moving across the frame.
- Two faces remaining visible.
- Faces crossing paths.
- Temporary missed detections.
- A person leaving the frame.
- A person entering the frame.

Where possible, visualize track IDs on frames.

Record identity switches and tracking failures.

## 9.3 Track-level data

The eventual preprocessing pipeline should retain:

- Source video.
- Video label.
- Track ID.
- Frame index.
- Timestamp.
- Crop path.
- Bounding box.
- Detection confidence.

This metadata should make it possible to reconstruct facial sequences for temporal modeling.

---

# 10. DATASET STRATEGY

## 10.1 Primary dataset

Use FaceForensics++ as the primary dataset.

The official dataset download script has already been obtained through the access process.

Its local location has been:

`scripts/faceforensics_download_v4.py`

The dataset contains authentic video sequences and manipulated sequences produced by several deepfake techniques.

We initially selected the `c23` compression level.

## 10.2 Manipulation methods

Relevant methods include:

- Deepfakes
- FaceSwap
- Face2Face
- NeuralTextures

Only use methods that are actually available through the current dataset access and files.

## 10.3 Downloading

The EU2 server previously worked.

Example commands used:

```bash
python scripts/faceforensics_download_v4.py data/ffpp -d original -c c23 -t videos -n 1 --server EU2
```

```bash
python scripts/faceforensics_download_v4.py data/ffpp -d Deepfakes -c c23 -t videos -n 1 --server EU2
```

Do not automatically download the complete dataset.

Ask permission before substantial downloads.

Check disk usage and dataset licensing conditions.

## 10.4 Initial dataset preparation

Begin with a small pilot subset.

The pilot should contain:

- Authentic videos.
- Manipulated videos.
- Multiple source identities where available.
- Multiple manipulation methods if practical.

Verify all labels and source relationships.

Inspect sample frames and metadata.

Measure preprocessing failure rates.

Do not begin large-scale preprocessing until the detection pipeline is reasonably reliable.

## 10.5 Data splitting

This is critically important.

**Never randomly split extracted frames from the same video across training and testing.**

Such a split would create substantial data leakage.

Instead:

1. Establish source-video and manipulation relationships.
2. Use appropriate official splits where available.
3. Keep related original and manipulated content within the correct split grouping.
4. Avoid overlapping identities or source content between train and test when evaluating generalization.
5. Validate that no near-duplicate sequences cross the split boundary.

Keep a held-out test set that is not used for hyperparameter tuning.

## 10.6 Labels

Start with binary labels:

- Authentic: 0
- Manipulated: 1

Also preserve the original manipulation type.

This allows future evaluation by manipulation method.

Never overwrite the original dataset labels.

## 10.7 Dataset artifacts

Create a metadata manifest rather than relying only on filenames or folder names.

A useful future format might include:

```text
video_id
source_video_id
manipulation_type
binary_label
split
track_id
frame_index
timestamp
image_path
```

Expand the schema only when necessary.

## 10.8 Compression

Compression can affect deepfake detection.

Begin with `c23`.

If sufficient time remains, compare results on other compression levels.

Do not let the classifier learn trivial compression differences between the real and fake classes.

Match preprocessing and compression conditions wherever possible.

## 10.9 Possible secondary dataset

Celeb-DF v2 may be considered for cross-dataset testing, subject to availability and usage conditions.

Cross-dataset evaluation is a stretch goal, not a prerequisite for completing the baseline.

---

# 11. FOUR-BRANCH MODEL ARCHITECTURE

The proposed final system contains four analysis branches.

Each branch should be developed and evaluated separately before fusion.

The branch designs below are starting hypotheses, not fixed architectures that must be retained regardless of performance.

---

## BRANCH 1 — SPATIAL ANALYSIS

### Objective

Detect visual artifacts and inconsistencies within individual facial frames.

Potential evidence includes:

- Unusual textures.
- Facial blending artifacts.
- Boundary inconsistencies.
- Localized rendering irregularities.
- Abnormal skin detail.
- Other spatial features learned by the CNN.

Do not assume every manipulated image contains visible artifacts.

### Proposed architecture

Begin with a lightweight pretrained CNN, such as:

- ResNet18, or
- EfficientNet-B0.

Prefer transfer learning rather than training a large CNN from scratch.

### Input

RGB face crops, initially 224 × 224.

Use the normalization required by the chosen pretrained architecture.

### Model development

1. Select and justify an architecture.
2. Load pretrained weights.
3. Replace the final classification layer.
4. Begin with a binary classification head.
5. Test a forward pass.
6. Verify output dimensions.
7. Fine-tune on labeled face crops.
8. Evaluate on validation data.
9. Compare performance against a simple baseline.

### Training strategy

Initially consider:

- Freezing most backbone layers.
- Training the classifier head.
- Unfreezing selected layers for fine-tuning.
- Using small batch sizes.
- Monitoring validation performance.

Do not automatically fine-tune every layer.

### Spatial branch output

The model should eventually expose both:

- A classification score.
- A learned feature embedding.

The embedding will be useful for temporal modeling and fusion.

---

## BRANCH 2 — TEMPORAL ANALYSIS

### Objective

Identify inconsistencies that emerge across time rather than within isolated frames.

Examples may include:

- Inconsistent facial appearance.
- Flickering artifacts.
- Sudden changes in facial features.
- Unnatural frame-to-frame transitions.
- Temporal instability in manipulated regions.

Temporal artifacts are not guaranteed to exist.

### Proposed architecture

Begin with a lightweight model using:

**Shared CNN feature extractor → GRU or LSTM → Classification head**

The spatial CNN can provide per-frame embeddings.

A GRU is a reasonable starting point because it is simpler than many transformer architectures.

### Input

Sequences of frames from the same facial track.

For example, an initial experiment might use sequences of 8 or 16 sampled frames.

The appropriate sequence length and sampling interval must be experimentally selected.

### Important prerequisites

- Consistent face tracking.
- Accurate temporal ordering.
- Sufficient frame sampling.
- Handling missing detections.
- Avoiding identity switches.

### Model development

1. Extract CNN embeddings from consecutive frames.
2. Construct fixed-length sequences.
3. Verify sequence shapes.
4. Train a small recurrent classifier.
5. Evaluate video-level performance.
6. Compare against simple averaging of spatial predictions.
7. Record additional runtime and memory requirements.

### Temporal baseline

Before training an LSTM or GRU, evaluate whether averaging spatial predictions already provides strong video-level performance.

The recurrent model must demonstrate an advantage over this simpler method.

### Temporal branch output

A sequence-level feature embedding and manipulation probability.

---

## BRANCH 3 — FREQUENCY-DOMAIN ANALYSIS

### Objective

Investigate whether manipulated facial images contain statistically useful frequency patterns that differ from authentic images.

### Proposed methods

Begin by comparing:

- Fast Fourier Transform (FFT).
- Discrete Cosine Transform (DCT).

These techniques represent image information in terms of spatial frequencies rather than ordinary pixel locations.

### Initial experiments

1. Apply FFT/DCT to sample facial images.
2. Visualize frequency representations.
3. Compare authentic and manipulated examples.
4. Examine the effect of compression.
5. Determine whether features contain useful discriminatory information.

Do not train a frequency classifier before understanding the representations.

### Proposed model

Use a lightweight CNN or other appropriate classifier operating on frequency-domain features.

Potential designs include:

- A CNN trained on log-magnitude spectra.
- A lightweight classifier using engineered frequency statistics.

Use evidence to decide.

### Important methodological warning

Frequency models are especially vulnerable to learning dataset artifacts.

For example, they might distinguish:

- Different compression settings.
- Different image resizing methods.
- Different video encoding pipelines.

These differences may correlate with labels without representing genuine deepfake evidence.

Therefore, control preprocessing carefully and compare across compression levels where possible.

### Frequency branch output

A learned frequency-domain embedding and manipulation score.

---

## BRANCH 4 — FACIAL MOTION AND FORENSIC CONSISTENCY

### Objective

Investigate whether facial movement, geometry, and motion patterns provide evidence that complements visual and temporal features.

This branch should emphasize measurable motion-related signals rather than speculative physiological claims.

### Potential techniques

- Optical flow.
- Facial landmark tracking.
- Relative landmark motion.
- Facial geometry over time.
- Motion consistency between adjacent frames.

### Initial implementation

Begin with facial landmarks or optical flow rather than an unnecessarily complex end-to-end model.

Possible workflow:

1. Detect and track a face.
2. Extract landmarks or optical-flow information.
3. Compute motion-related features.
4. Normalize features appropriately.
5. Train a simple classifier.
6. Evaluate whether the features distinguish authentic and manipulated sequences.

### Potential model

Use a lightweight MLP, temporal encoder, or small recurrent model, depending on the feature representation.

### Important limitations

Motion differences can result from:

- Head movement.
- Camera movement.
- Compression.
- Frame rate.
- Occlusion.
- Tracking errors.
- Normal facial expressions.

Do not interpret all unusual movement as evidence of manipulation.

### Motion branch output

A forensic/motion embedding and manipulation score.

---

# 12. FEATURE FUSION

## 12.1 Objective

Combine the information produced by the four branches into one video-level prediction.

The goal is to determine whether the branches provide complementary information.

## 12.2 Feature representations

Let:

- `z_s` represent spatial features.
- `z_t` represent temporal features.
- `z_f` represent frequency features.
- `z_m` represent motion/forensic features.

The precise dimensions depend on the selected architectures.

## 12.3 Baseline fusion

Begin with feature concatenation:

```text
Spatial embedding ──────┐
                        │
Temporal embedding ─────┤
                        ├── Concatenation ── MLP ── Real/Fake
Frequency embedding ────┤
                        │
Motion embedding ───────┘
```

The MLP produces a final manipulation probability.

## 12.4 Training approach

Initially consider training individual branches and then training a separate fusion head using their outputs.

Freezing branch encoders may reduce the computational cost.

Only investigate joint fine-tuning if it is justified and feasible.

## 12.5 Gated fusion

If simple concatenation works, investigate whether learned gates improve performance.

A gating network can learn different weights for branch embeddings.

However, these weights should not automatically be interpreted as explanations of individual predictions.

## 12.6 Advanced fusion

Cross-attention or more complicated multimodal fusion is optional.

Do not introduce it unless simpler approaches have been evaluated and clear benefits are plausible.

## 12.7 Fusion comparisons

At minimum, compare:

- Spatial only.
- Spatial + temporal.
- Spatial + frequency.
- Spatial + motion.
- All four branches.

Perform ablation experiments to determine whether removing a branch improves or reduces performance.

**The four-branch system is successful only if the evidence supports its benefits. More branches do not automatically mean better detection.**

---

# 13. PYTORCH TRAINING FRAMEWORK

Build a reusable training framework rather than writing entirely separate training loops for every model.

However, avoid overengineering the framework before the first baseline works.

## 13.1 Dataset and DataLoader

Use PyTorch Dataset and DataLoader components to:

- Load labeled images or sequences.
- Apply the correct transformations.
- Construct batches.
- Supply labels.
- Support efficient iteration.

Ensure that augmentations used for training are not inadvertently applied during evaluation.

## 13.2 Training loop

A typical training epoch should:

1. Set the model to training mode.
2. Load a batch.
3. Move data to the selected device.
4. Clear previous gradients.
5. Perform a forward pass.
6. Calculate loss.
7. Perform backpropagation.
8. Update model parameters.
9. Record training statistics.

## 13.3 Validation loop

Validation should:

1. Set the model to evaluation mode.
2. Disable gradient recording.
3. Process validation batches.
4. Compute predictions.
5. Calculate loss and metrics.
6. Record results.

Do not use the held-out test set for model selection.

## 13.4 Loss function

Binary classification may use binary cross-entropy with logits.

Confirm the model output shape and target format.

Avoid applying sigmoid twice when using a loss function that already handles logits.

Explain this distinction when implementing the model.

## 13.5 Optimizer

A reasonable starting candidate is AdamW.

The learning rate and weight decay should be selected through controlled experiments.

Do not choose arbitrary hyperparameters without explaining their role.

## 13.6 Learning-rate scheduling

Introduce a scheduler only after the baseline training loop works.

Track whether it improves convergence.

## 13.7 Reproducibility

Record:

- Random seeds.
- Model architecture.
- Model initialization.
- Data splits.
- Transformations.
- Hyperparameters.
- Dependency versions.
- Device.
- Relevant experiment metadata.

Explain that full determinism is not always guaranteed across hardware and operations.

## 13.8 Model checkpoints

Save useful checkpoints containing:

- Model state.
- Relevant training configuration.
- Epoch.
- Validation metrics.
- Optimizer state when resuming training is needed.

Checkpoints should be saved outside tracked source directories unless explicitly approved.

Verify that checkpoints can be reloaded.

---

# 14. GPU TRAINING ON APPLE M5 MACBOOK AIR

## 14.1 Device selection

Prefer the MPS backend when supported.

Use CPU where an operation is unsupported or demonstrably more suitable.

Report the selected device.

## 14.2 Training sanity test

Before any long training run:

1. Load the model.
2. Move it to MPS.
3. Generate or load a tiny batch.
4. Run a forward pass.
5. Compute a loss.
6. Run backpropagation.
7. Perform an optimizer step.
8. Confirm that the operation completes.
9. Check for invalid values.

Do not assume model training works merely because matrix multiplication worked.

## 14.3 Memory management

Because the MacBook Air has limited unified memory and passive cooling:

- Start with small batches.
- Prefer lightweight CNN backbones.
- Use transfer learning.
- Cache reusable embeddings if appropriate.
- Avoid loading entire datasets into RAM.
- Avoid keeping unnecessary computation graphs.
- Test memory usage under realistic batch sizes.
- Use moderate sequence lengths initially.
- Avoid simultaneously training all four branches.

Do not assume a specific batch size will fit without testing.

## 14.4 GPU benchmarking

Benchmark on representative training workloads.

Record:

- Time per batch.
- Time per epoch.
- GPU versus CPU performance where useful.
- Memory use where measurable.
- Stability during longer training.
- Any unsupported operations.

The MPS backend is preferred, but actual performance should be verified.

## 14.5 CPU fallback

If an operation is unsupported on MPS:

1. Identify the unsupported operation.
2. Check for a supported alternative.
3. Explain the impact of a CPU fallback.
4. Test correctness after changing devices.

Do not silently enable fallback for the entire workflow without explaining the consequences.

## 14.6 External compute

Local MPS training is the default.

Only suggest Colab, Kaggle, or other remote GPUs if actual training constraints make it necessary.

Do not assume remote compute is required.

## 14.7 Model efficiency

Begin with:

- ResNet18 or a comparable small backbone.
- Small recurrent models.
- Lightweight frequency classifiers.
- Compact fusion heads.

Larger architectures should be justified through experiment results.

---

# 15. REQUIRED TRAINING CHECKPOINTS

Every model must pass the following checks.

## Checkpoint A — Data inspection

- Can all requested data files be opened?
- Are labels correct?
- Are real and fake classes represented?
- Are image shapes consistent?
- Are pixel values correctly normalized?
- Are there corrupted or empty samples?
- Are train/validation/test groups separated correctly?
- Are preprocessing failures logged?

## Checkpoint B — Model initialization

- Does the model load?
- Are pretrained weights available?
- Does the classifier output the correct dimensions?
- Are the intended layers trainable?
- Are the parameters on the correct device?

## Checkpoint C — Forward pass

- Does one batch produce predictions?
- Are shapes correct?
- Are outputs finite?
- Is the loss finite?

## Checkpoint D — Backpropagation

- Does backward propagation work?
- Are gradients finite?
- Are gradients present for intended trainable parameters?
- Do optimizer steps update weights?

## Checkpoint E — Tiny-subset overfitting

Before full training, attempt to fit a very small, fixed subset.

This is a useful diagnostic because the model should generally be capable of learning a small training set.

If it cannot, investigate the implementation, labels, optimizer, and loss.

## Checkpoint F — Short training run

Run a brief pilot training experiment.

Inspect:

- Training loss.
- Validation loss.
- Accuracy or other metrics.
- Runtime.
- Device behavior.

Do not launch an extensive training experiment until the pilot works.

## Checkpoint G — Full experiment

Train using an agreed configuration and a suitable stopping criterion.

Save checkpoints and experiment logs.

## Checkpoint H — Evaluation

Evaluate on validation data during development and on the untouched test set when appropriate.

Calculate:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- ROC-AUC when valid.
- Video-level performance.

Also inspect error cases.

## Checkpoint I — Reproducibility

Reload the saved checkpoint and confirm that it produces consistent predictions under the same evaluation conditions.

---

# 16. VIDEO-LEVEL CLASSIFICATION

The final FakeOut prediction should be video-level.

## 16.1 Initial baseline

For the spatial model:

1. Sample frames.
2. Detect faces.
3. Classify individual face crops.
4. Aggregate predictions into a video score.

Start with simple aggregation, such as mean probability.

## 16.2 Multiple faces

Consider how videos containing multiple tracked faces should be aggregated.

Do not assume all faces belong to the same identity or have been manipulated.

Possible strategies include:

- Track-level prediction followed by video aggregation.
- Maximum track-level suspicion.
- Mean track-level probability.

Each approach has limitations.

Choose based on the task definition and validation data.

## 16.3 Threshold selection

The classification threshold should be selected using validation data.

Do not tune it on the held-out test set.

Report threshold-dependent and threshold-independent metrics where appropriate.

## 16.4 Unusable videos

If preprocessing yields no valid facial evidence, the system should report that the video cannot be evaluated reliably.

Do not force a confident real/fake classification from missing evidence.

---

# 17. EVALUATION AND SCIENTIFIC VALIDITY

## 17.1 Baselines

A strong project should compare the final system against simpler alternatives.

At minimum:

- Spatial CNN on individual faces.
- Spatial CNN with video-level averaging.
- Spatial + temporal model.
- Spatial + frequency model.
- Spatial + motion model.
- Four-branch fusion model.

Additional comparisons may be added if justified.

## 17.2 Ablation study

Remove one branch at a time and evaluate the resulting system.

This determines whether a branch is providing useful information.

Record the impact on:

- Accuracy.
- F1-score.
- AUC.
- Runtime.
- Memory requirements.

## 17.3 Generalization

Where feasible, evaluate across:

- Different identities.
- Different manipulation methods.
- Different compression levels.
- Different source videos.
- A secondary dataset.

Distinguish in-dataset and cross-dataset results.

## 17.4 Error analysis

Inspect false positives and false negatives.

Investigate whether failures correlate with:

- Low resolution.
- Compression.
- Head orientation.
- Face size.
- Lighting.
- Occlusion.
- Tracking failures.
- Manipulation method.

Do not make causal claims without supporting experiments.

## 17.5 Data leakage prevention

Ensure that:

- Related source and manipulated videos do not leak across partitions.
- Frames from the same video are not split across training and testing.
- Model selection is not performed on test data.
- Experiment preprocessing is consistent.
- Labels do not correlate with unrelated dataset artifacts.

## 17.6 Reporting

For each significant result, report:

- Dataset and split.
- Model configuration.
- Evaluation level.
- Metric definitions.
- Confidence threshold where relevant.
- Limitations.

Do not describe a model as highly accurate without stating how that accuracy was measured.

---

# 18. EXPERIMENT TRACKING

Maintain an experiment log as the project develops.

A simple CSV file or Markdown table is sufficient initially.

Suggested fields:

```text
experiment_id
date
model
dataset
split
input_size
frame_interval
sequence_length
batch_size
learning_rate
optimizer
epochs
device
training_time
validation_metrics
test_metrics
notes
```

Only include fields relevant to a particular experiment.

For major comparisons, save:

- Training curves.
- Confusion matrices.
- Relevant metric tables.
- Example predictions.
- Error-analysis figures.

Do not introduce large experiment-tracking dependencies unless necessary.

---

# 19. POTENTIAL FINAL INFERENCE PIPELINE

The intended final inference process is:

```text
Input video
    |
    v
Video validation
    |
    v
Frame sampling
    |
    v
Face detection
    |
    v
Face tracking and crop extraction
    |
    +------------------------------+
    |                              |
    v                              v
Spatial features              Temporal sequences
    |                              |
    v                              v
Spatial CNN                  Temporal encoder
    |                              |
    +------------------------------+
    |
    +------------------------------+
    |                              |
    v                              v
Frequency features           Motion/landmark features
    |                              |
    v                              v
Frequency encoder            Motion encoder
    |                              |
    +------------------------------+
    |
    v
Feature alignment and fusion
    |
    v
Video-level classifier
    |
    v
Real / Fake probability
    |
    v
Result with limitations
```

This is the conceptual architecture.

The actual implementation should be adapted based on the experiments.

---

# 20. INTERPRETABILITY AND EXPLAINABILITY

Explainability is a useful later extension.

Possible methods include:

- Grad-CAM for spatial CNNs.
- Frequency feature visualization.
- Temporal score plots.
- Motion feature visualizations.
- Branch ablation comparisons.

Do not claim that attention or gating weights are definitive explanations of the model's decisions.

Do not present heatmaps as proof of manipulation.

Explainability results should be interpreted cautiously.

---

# 21. SOFTWARE QUALITY

## 21.1 Modular structure

As the project grows, consider separating:

- Video utilities.
- Face detection.
- Face tracking.
- Dataset handling.
- Model definitions.
- Training.
- Evaluation.
- Inference.
- Experiment configuration.

Do not split everything into separate modules immediately.

Refactor when the existing code becomes difficult to maintain.

## 21.2 Clear interfaces

Use consistent input and output conventions.

For example:

- OpenCV frames use BGR.
- Neural-network image tensors use the expected RGB representation.
- Bounding boxes have a documented coordinate convention.
- Model probabilities and logits are clearly distinguished.

Avoid implicit format conversions.

## 21.3 Robustness

Handle:

- Missing files.
- Unreadable videos.
- Invalid FPS values.
- Missing models.
- Empty detections.
- Invalid crops.
- Out-of-bounds coordinates.
- Invalid model inputs.
- Failed output writes.
- Unsupported GPU operations.

Do not silently ignore failures.

## 21.4 Testing

Use `pytest` where appropriate.

Include unit tests for deterministic operations and integration tests for meaningful pipelines.

Computer vision outputs should also undergo visual inspection.

## 21.5 Avoid unnecessary optimization

Correctness and reproducibility come first.

Optimize when measurements identify a bottleneck.

---

# 22. REPOSITORY MAINTENANCE

Be proactive about project files.

## 22.1 `requirements.txt`

Update when new external libraries are installed.

Use compatible, verified versions.

Do not add standard-library modules.

Avoid accidentally listing conflicting OpenCV distributions.

If new GPU or machine-learning dependencies are introduced, record them.

## 22.2 `.gitignore`

Keep generated and local-only artifacts out of Git.

Check relevant entries for:

```text
.venv/
__pycache__/
.DS_Store
data/
```

Also consider ignoring:

- Large training checkpoints.
- Temporary logs.
- Cache directories.
- Generated predictions.
- Local experimental outputs.
- Downloaded large model artifacts.

Do not blindly ignore all model files without deciding how users will obtain required pretrained weights.

## 22.3 `README.md`

Keep the README updated with:

- Project overview.
- Research objective.
- Current implementation.
- Setup requirements.
- How to run the code.
- GPU setup.
- Dataset setup.
- Model training instructions.
- Evaluation procedures.
- Known limitations.

Do not represent planned features as completed.

## 22.4 Model files

Inspect licensing and sizes before committing pretrained models.

If models should not be tracked, document how to obtain them.

## 22.5 Checkpoints

Training checkpoints should normally remain outside ordinary Git tracking unless explicitly approved.

## 22.6 Commit recommendations

After a meaningful milestone, suggest an appropriate commit message.

Examples:

- `Implement reusable video and face preprocessing`
- `Evaluate YuNet and MediaPipe face detectors`
- `Add dataset loading and split validation`
- `Train spatial CNN baseline`
- `Implement temporal feature model`
- `Add frequency analysis branch`
- `Implement facial motion features`
- `Evaluate four-branch feature fusion`

These are suggestions, not authorization to commit.

Never push without my explicit instruction.

---

# 23. TEN-WEEK DEVELOPMENT ROADMAP

Treat this as a flexible project roadmap rather than a rigid calendar.

The project has already made progress in preliminary preprocessing.

## Week 1 — Environment and initial preprocessing

Objectives:

- Configure Python environment.
- Set up repository.
- Understand OpenCV video handling.
- Extract frames.
- Implement basic face detection.
- Crop and preprocess faces.

Status: Substantial progress already completed.

## Week 2 — Face detection reliability

Objectives:

- Evaluate YuNet against MediaPipe.
- Test no-face videos.
- Reduce false positives.
- Handle arbitrary face positions.
- Implement basic preprocessing regression tests.

Deliverable: A face detection pipeline supported by experimental evidence.

## Week 3 — Dataset preparation

Objectives:

- Create a small FaceForensics++ pilot dataset.
- Validate labels.
- Establish leakage-resistant splits.
- Generate processed crops and metadata.
- Implement a PyTorch Dataset and DataLoader.

Deliverable: Reproducible training data pipeline.

## Week 4 — Spatial CNN baseline

Objectives:

- Select a pretrained lightweight backbone.
- Verify MPS training.
- Implement model and training loop.
- Run sanity checks.
- Train a baseline.
- Evaluate predictions.

Deliverable: A trained spatial deepfake detector.

## Week 5 — Temporal analysis

Objectives:

- Construct tracked face sequences.
- Extract per-frame embeddings.
- Implement a lightweight GRU or LSTM.
- Train and evaluate.
- Compare against spatial prediction averaging.

Deliverable: Temporal branch and comparison results.

## Week 6 — Frequency analysis

Objectives:

- Explore FFT/DCT representations.
- Visualize frequency features.
- Train a lightweight classifier.
- Evaluate compression sensitivity.
- Compare against spatial baseline.

Deliverable: Frequency branch and experimental results.

## Week 7 — Motion and forensic features

Objectives:

- Extract landmarks or optical-flow features.
- Validate their reliability.
- Train a lightweight model.
- Evaluate standalone performance.

Deliverable: Motion/forensic branch.

## Week 8 — Feature fusion

Objectives:

- Combine branch embeddings.
- Implement simple concatenation fusion.
- Train the fusion head.
- Evaluate branch combinations.
- Investigate gating if feasible.

Deliverable: Integrated multi-branch classifier.

## Week 9 — Evaluation and ablations

Objectives:

- Run held-out evaluations.
- Perform branch ablations.
- Inspect errors.
- Evaluate computational cost.
- Investigate robustness and generalization.

Deliverable: Comparative experimental results.

## Week 10 — Finalization

Objectives:

- Clean up inference workflow.
- Verify reproducibility.
- Complete documentation.
- Prepare visualizations.
- Summarize results and limitations.
- Prepare academic report or presentation materials.

Deliverable: Complete project and defensible evaluation.

### Scheduling flexibility

If the spatial baseline or dataset preparation takes longer than expected, reduce the complexity of subsequent branches.

Do not sacrifice experimental validity to meet an arbitrary timeline.

Prioritize meaningful tested functionality over a large number of incomplete features.

---

# 24. OPTIONAL EXTENSIONS

The following are optional and should not distract from the core project:

- Cross-dataset evaluation with Celeb-DF.
- Multi-scale spatial analysis.
- More advanced temporal attention.
- Gated feature fusion.
- Grad-CAM visualizations.
- Compression robustness studies.
- Model calibration.
- GPU inference optimization.
- An interactive interface for video upload.
- Visualized frame-level predictions.
- Confidence and uncertainty reporting.

Introduce these only after the core system works.

---

# 25. HOW YOU MUST COMMUNICATE WITH ME

I prefer detailed but focused explanations.

For each task, include:

**What we're doing**

Explain the immediate objective.

**Why we're doing it**

Connect the objective to the FakeOut pipeline.

**How it works**

Explain the key Python logic, library calls, or mathematical ideas.

**What changes**

Identify the files and functions being modified.

**How to verify**

Provide a reproducible command or test.

**What to expect**

Explain the expected output.

**What the results mean**

Interpret the observations rather than merely confirming that code ran.

Then stop at a meaningful checkpoint.

### Additional requirements

- Do not overwhelm me with several unrelated tasks.
- Do not skip explanations because the code appears simple.
- Do not repeatedly ask questions whose answers are already available in the repository.
- Do not silently replace code I wrote.
- Do not assume a model is correct because a script finished successfully.
- Do not modify several parts of the project while debugging one issue.
- Do not automatically train expensive models.
- Do not automatically download large datasets.
- Do not install packages without explaining the reason.
- Do not present guesses as facts.
- Do not invent metrics.
- Do not continue beyond important experimental checkpoints without my approval.

When debugging, inspect the actual code and outputs.

If two apparently identical implementations behave differently, investigate the surrounding state, inputs, configuration, and resource lifecycle rather than inventing an explanation.

---

# 26. WHAT YOU MUST DO IN YOUR FIRST CODEX SESSION

Do not start by writing new architecture code.

Your first task is to inspect and understand the actual FakeOut repository.

### Initial inspection

1. Inspect the directory structure.
2. Read `src/video_utils.py`.
3. Read `requirements.txt`.
4. Read `.gitignore`.
5. Read `README.md`.
6. Inspect existing model files.
7. Identify sample videos and generated outputs.
8. Check Git status.
9. Verify relevant installed library versions.
10. Confirm MPS availability if needed.

Do not modify source files during this initial inspection.

Do not install or download anything.

Do not create commits.

Do not push to GitHub.

### Initial report

Give me a concise but substantive summary covering:

- Existing working features.
- Current code structure.
- Dependencies.
- Known weaknesses.
- Any differences between the repository and this plan.
- The smallest recommended next development task.

### First development task

Begin by evaluating whether YuNet is supported by the installed OpenCV version.

Use the appropriate Python environment.

Explain the results.

Then guide me through a controlled comparison of YuNet and BlazeFace using the two existing sample videos.

**Stop after the first meaningful verification checkpoint and wait for my response.**

---

# 27. FINAL NON-NEGOTIABLE INSTRUCTIONS

1. Never push to GitHub unless I explicitly instruct you to do so.
2. Never commit changes unless I explicitly approve.
3. Never discard or overwrite existing work without permission.
4. Always inspect relevant code before editing it.
5. Work on one manageable development step at a time.
6. Explain the reasoning behind important code and design decisions.
7. Test every meaningful implementation change.
8. Provide expected versus observed outcomes.
9. Validate computer vision behavior visually and quantitatively.
10. Never invent experiment results or performance metrics.
11. Prevent dataset leakage.
12. Maintain reproducible model training.
13. Use Apple MPS for training when supported and beneficial.
14. Keep models small enough to be practical on my MacBook Air.
15. Implement the four branches progressively.
16. Evaluate individual branches before fusion.
17. Demonstrate whether fusion genuinely improves performance.
18. Proactively maintain dependencies, documentation, and Git ignore rules.
19. Do not confuse preliminary demonstrations with validated performance.
20. Preserve my role in understanding, implementing, testing, and directing the project.

**The central objective is to build a reliable and scientifically defensible four-branch deepfake detection system while ensuring that I understand every significant part of its development.**

Do not attempt to complete the whole project immediately.

Start by inspecting the repository, verifying the current state, and proposing the first small, testable step.
