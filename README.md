# FakeOut

FakeOut is a local deepfake-video analysis project. It combines four kinds of evidence—face appearance, changes over time, image-frequency patterns and facial motion—with a learned fusion model. Its browser interface shows an overall score, individual branch scores, a navigable timeline and motion highlights at relevant timestamps.

This is a course research prototype. Scores can be wrong and should support human inspection, not establish whether a person or recording is authentic.

![FakeOut upload screen, with no personal video selected](docs/images/fakeout-interface.png)

## Requirements

The verified development platform is **native Apple Silicon macOS with Python 3.11**; the current environment uses Python 3.11.17. Training uses PyTorch MPS where supported. The web service uses CPU for its main inference pipeline; the pretrained mouth-feature extractor can use available MPS. Other operating systems and Python versions have not been validated.

You need Python 3.11, FFmpeg (video playback conversion and audio processing), sufficient disk space for Python/PyTorch, and a modern browser. Node.js is optional for the browser-component tests; these were checked with Node 22.23.4. No API keys or cloud account are required to run the local interface.

## Install from a fresh clone

On a Mac with Homebrew installed, clone the public repository and install the dependencies. Skipping automatic LFS downloads avoids downloading the archive twice; the setup command below downloads the published release instead.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/pritha-bhojnagarwala/FakeOut.git
cd FakeOut
```

From the repository root:

```bash
brew install python@3.11 ffmpeg
python3.11 -m venv .venv-mac
.venv-mac/bin/python -m pip install --upgrade pip
.venv-mac/bin/python -m pip install -r requirements.txt
.venv-mac/bin/python -m pip check
```

[requirements.txt](requirements.txt) pins the full application's dependencies. `mac/setup.sh` installs a smaller spatial-training environment; use the root requirements above for the complete project. Do not install a second, conflicting OpenCV package into the same environment.

Check PyTorch and the training accelerator:

```bash
.venv-mac/bin/python -c 'import platform, torch; print(platform.machine(), torch.__version__); print("MPS available:", torch.backends.mps.is_available())'
```

A native Apple Silicon training setup should print `arm64` and `MPS available: True`. CPU-only source tests and the interface preview do not require MPS. The standard local server needs no environment variables or `.env` file.

## Run the trained application

Download and verify the approximately 251 MiB [research model bundle](https://github.com/pritha-bhojnagarwala/FakeOut/releases/tag/models-v1), then start the application:

```bash
.venv-mac/bin/python tools/setup_models.py
bash mac/demo.sh
```

The installer pins the archive and per-file SHA-256 checksums in [models/release.json](models/release.json), verifies compatible source files, and installs the model artifacts into `runs/` and `models/`. It does not download the training datasets. Run it from a clean clone: it refuses to replace different existing models unless explicitly passed `--replace`. The exported metadata uses project-relative paths and retains integrity checks. Its source bindings cover the smaller application folder and web assets; inference does not require `research/`. Learned parameters and decision settings match the retained local model.

If you already downloaded `fakeout-models-v1.zip`, use:

```bash
.venv-mac/bin/python tools/setup_models.py --archive /path/to/fakeout-models-v1.zip
```

The same audited archive is backed by Git LFS at `release-assets/fakeout-models-v1.zip`. If the release download is temporarily unavailable, install Git LFS and use this fallback:

```bash
brew install git-lfs
git lfs install --local
git lfs pull --include="release-assets/fakeout-models-v1.zip"
.venv-mac/bin/python tools/setup_models.py --archive release-assets/fakeout-models-v1.zip
```

### Interface-only preview

To inspect the interface without downloading the model bundle:

```bash
.venv-mac/bin/python app/server.py \
  --checkpoint runs/source-preview/missing.pt \
  --output runs/source-preview --port 8766
```

Open [http://127.0.0.1:8766/](http://127.0.0.1:8766/) on the same computer. Stop the foreground server with Ctrl+C. A missing-checkpoint message and an unavailable analysis service are expected in this mode; the application does not invent predictions. Opening `app/index.html` directly is insufficient because analysis and video streaming need the Python server.

### Using the trained demo

After model setup, run:

```bash
bash mac/demo.sh
```

Open [http://127.0.0.1:8765/](http://127.0.0.1:8765/). Choose a video, then select **Analyze video**. Supported upload extensions are MP4, MOV, AVI, WebM and MKV, up to 250 MB; decoding depends on the installed codecs. Use a short, consented clip with a clearly visible face. Recheck samples a different starting phase; it does not retrain the model. The player can create an H.264/AAC preview while analysis continues to use the original upload.

The launcher expects these locally trained artifacts:

| Path | Purpose |
| --- | --- |
| `runs/spatial_full_local_fresh_v1/selected.pt` | Spatial checkpoint |
| `runs/temporal_gru_v1/` | Temporal GRU model and metadata |
| `runs/frequency_fft_v1/report.json` | Frequency model metadata and referenced estimators |
| `runs/motion_upgrade_hybrid_v1/model.json` | Hybrid motion model and referenced estimators |
| `runs/lip_audio_heads_v1/model.json` | Separate lip/audio timing check |
| `runs/fusion_v1/model.json` | Original learned fusion |
| `runs/experiments_v5/model.json` | Retained headline fusion and referenced improvement models |
| `models/lipreading/resnet18_mstcn_video.pth` | External pretrained mouth encoder |

These are **not standalone files**: the released bundle supplies the additional estimators, checkpoints and metadata they reference. Historical training outputs remain local; the exported copy removes machine-specific paths and rebinds dependent checksums. The official encoder link in the credits supplies only that encoder, while the FakeOut model release supplies the complete inference bundle. Do not mix artifacts from different releases.

The retained deployed model is `experiments_v5`; later research candidates were not promoted. Do not replace it with the latest experiment merely because its folder number is higher.

On the configured Mac, an optional login service avoids keeping a terminal open:

```bash
.venv-mac/bin/python mac/background.py install
.venv-mac/bin/python mac/background.py status
# To stop it:
.venv-mac/bin/python mac/background.py stop
```

Install this service only after setting up the full demo. Its logs are under `runs/demo_service/`. If port 8765 is occupied, use the existing service or stop it before starting another copy. The server listens on `127.0.0.1`, not a public website address.

## Sample data and preprocessing

No personal videos or restricted datasets are supplied. This generated test pattern exercises video decoding and the no-face outcome without downloading a dataset:

```bash
mkdir -p data/samples
ffmpeg -f lavfi -i testsrc2=size=320x240:rate=25 -t 2 -an \
  -pix_fmt yuv420p data/samples/no-face.mp4
.venv-mac/bin/python -m src.video_utils \
  --video data/samples/no-face.mp4 --output runs/no-face-crops \
  --interval 1 --max-detection-size 640
```

Use a new or empty crop-output folder. The expected `runs/no-face-crops/manifest.json` records `no_usable_faces` and zero saved faces; this is not a genuine/fake classification. To prepare real crops, replace the input with a consented local video. The small YuNet detector is included and verified by SHA-256; crop metadata records source frame indices and timestamps.

For training data, request access from the dataset owners and follow their terms. The core FaceForensics++ experiment used originals plus Deepfakes, Face2Face, FaceSwap and NeuralTextures at c23/c40: 10,000 videos with a custom 6,000/2,000/2,000 train/validation/test split. Related source videos, manipulations and compression variants stay together. This is a project-specific protocol, not a claim to use the official benchmark split. Preserve its manifest and source groups when rerunning experiments.

Training and experiment entry points are grouped in [research/](research/README.md). Existing `python -m src.<module>` commands remain available through compatibility lookup; frozen historical runs can use `tools/research_workspace.py` to restore their original source paths in a separate workspace. See [the spatial report](docs/spatial_full_v1.md), [motion report](docs/motion_upgrade.md), [fusion report](docs/fusion.md) and [latest experiment report](docs/experiments_v7.md) for their protocols. `mac/train-fresh-local.sh` starts fresh ImageNet-pretrained spatial training only when its expected local dataset and protocol already exist. Historical research scripts are not a complete fresh-clone dataset/model installer.

## Tests

After installing the root requirements, run this subset, which uses synthetic fixtures and does not need the excluded trained classifiers or datasets:

```bash
.venv-mac/bin/python -m pytest -q \
  tests/test_app.py tests/test_playback.py tests/test_video_utils.py \
  tests/test_face_tracking.py tests/test_spatial.py tests/test_motion.py \
  tests/test_fusion.py tests/test_motion_overlay.py tests/test_lip_audio.py \
  tests/test_model_bundle.py tests/test_source_layout.py
```

It checks upload and server behavior, playback, crop handling, source-group separation, model/fusion invariants and motion/timing helpers. For the JavaScript components, install Node if needed and run:

```bash
brew install node
node --test tests/test_playback.cjs tests/test_motion_overlay.cjs tests/test_fusion_view.cjs
```

No npm packages are required. The source-layout tests also verify that moved research modules retain their contents and legacy import names. The complete research suite contains tests tied to excluded experiment manifests and optional comparison dependencies from `mac/requirements-experiments.txt`; running all tests on a source-only clone is not supported. Regression tests do not measure deepfake-detection accuracy; that requires the frozen data protocols and model artifacts.

## Project map

| Folder or file | Role |
| --- | --- |
| `app/index.html` | HTML/CSS/JavaScript user interface |
| `app/server.py` | Local HTTP service, upload queue and analysis coordination |
| `app/playback.py`, `app/playback.js` | Browser-compatible preview conversion and player handling |
| `app/motion-overlay.js`, `app/fusion-view.js` | Motion visualization and headline fusion display |
| `src/video_utils.py`, `src/spatial_data.py` | Face crops, manifests and split validation |
| `src/spatial.py`, `src/train_temporal.py`, `src/train_frequency_fft.py`, `src/motion.py` | The four evidence branches |
| `src/fusion.py` and other `src/` helpers | Learned fusion, inference dependencies and frozen model integrity bindings |
| `src/README.md`, `research/README.md`, `research/layout.json` | Source organisation, compatibility notes and a module inventory |
| `research/` | 122 training, evaluation, preparation and experimental modules, retained as research history |
| `mac/` | Native setup, benchmarking, fresh spatial training and demo service helpers |
| `models/` | Small face models, provenance and license notices |
| `third_party/lipreading/` | External research mouth-encoder implementation and license |
| `scripts/faceforensics_download_v4.py` | Dataset-provider download helper; access terms still apply |
| `tests/` | Python and JavaScript checks |
| `tools/setup_models.py`, `tools/export_models.py` | Verified model installation and inference-only export |
| `tools/research_workspace.py` | Restores historical source paths in a separate workspace for frozen research runs |
| `models/release.json`, `release-assets/`, `.github/workflows/model-release.yml` | Pinned model manifest, LFS archive and automated release publication |
| `docs/` | Protocols, results and experiment history |
| `REFLECTION.md` | Course learning reflection |
| `data/`, `runs/` | Local datasets, uploads, crops, weights and generated reports; excluded from Git |

## Results and limitations

The retained fusion produced the following diagnostic replays. Accuracy is conditional on scorable videos; unscorable inputs are not counted as correct.

| Dataset | Scorable / attempted | Accuracy | Balanced accuracy | Genuine false-positive rate |
| --- | ---: | ---: | ---: | ---: |
| FaceForensics++ | 2,000 / 2,000 | 90.70% | 90.34% | 10.25% |
| Celeb-DF replay subset | 100 / 100 | 86.00% | 88.05% | 6.25% |
| DFD archive | 3,393 / 3,424 | 53.11% | 67.36% | 14.61% |

See [the completed v7 report](docs/experiments_v7.md) for the retained baseline, candidate comparisons and qualifications. These datasets were examined during earlier development; the figures are **not new blind confirmation**. Later split repairs cannot undo historical model exposure. Estimated identity grouping is not human-verified. The 100-video Celeb-DF replay is not a full-dataset benchmark.

Main limitations and unfinished work:

- Transfer to unfamiliar datasets is substantially weaker than FF++ performance. Authentic videos can be flagged and manipulated videos can be missed. A displayed percentage is a model score, not a guaranteed probability.
- Sparse sampling can miss short or localized manipulations. Timestamps use frame index divided by nominal FPS rather than exact variable-frame-rate presentation times.
- Small, occluded or poorly visible faces and incomplete audio/mouth evidence can make checks unavailable. Motion highlights identify relevant anatomy and time windows, not proven tampered pixels. Missing-evidence checks are hidden.
- Motion checks are learned from video-level labels; a flag does not establish a specific biological abnormality. There is no rule that parallel-looking eyes prove AI generation.
- The model bundle is tied to its source version and research dependencies. There is no fresh blind external confirmation of the final combined system, and no validated public deployment or throughput guarantee. Reproducing training additionally requires licensed data and the historical split manifests; the inference release does not include them.
- Uploaded files, previews and analysis outputs remain locally under the chosen output folder. They are not automatically deleted; remove your local outputs when no longer needed. This is a single-machine research service, not a hardened multi-user hosting system.

## Credits and submission hygiene

- **Datasets:** [FaceForensics++](https://github.com/ondyari/FaceForensics), [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics), [Google/Jigsaw DeepFakeDetection](https://github.com/ondyari/FaceForensics/tree/master/dataset) and [LAV-DF](https://github.com/ControlNet/LAV-DF). Dataset access, consent and redistribution restrictions remain with their owners. Raw videos are not included.
- **Pretrained models:** torchvision ImageNet-pretrained ResNet18; [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet); [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker); and the [LRW visual speech encoder](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks). See [model provenance](models/README.md), [mouth-weight provenance](models/lipreading/provenance.json) and the retained [research license](third_party/lipreading/LICENSE). The mouth model is research-restricted; this project is not a reproduction of LipForensics.
- **Libraries/tools:** Python, PyTorch/torchvision, OpenCV, NumPy, SciPy, scikit-learn, MediaPipe, Pillow, FFmpeg, pytest and Node.js. Optional CLIP comparisons use OpenCLIP. Follow each component's license.
- **AI assistance:** AI tools helped implement, debug, evaluate and document the project. The student reflection describes their role and remaining learning goals.

`.gitignore` excludes datasets, local outputs, general archives, loose trained weights, virtual environments and common secret files. The single audited inference archive in `release-assets/` is intentionally tracked through Git LFS, with its release download pinned by checksum. Never force-add datasets or personal uploads. The small detector assets and external license/provenance notices are intentional source-distribution components. The submission repository and [model release](https://github.com/pritha-bhojnagarwala/FakeOut/releases/tag/models-v1) are public, so the assessor can access them without an invitation. Fresh-clone installation, public model download, analysis and playback were verified; see [the verification record](docs/reproducibility.md). No dataset videos or personal uploads belong in the source or release history.
