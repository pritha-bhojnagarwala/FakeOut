# Initial user interface checkpoint

The required-output supplement places an initial upload/playback/spatial-result
interface after structured spatial inference and before temporal analysis. This
is that first interface, not the finished four-branch application.

The page follows the user's dark reference design. It presents “Possible
manipulation”, “No manipulation flagged”, or “Unable to assess” first, with a
short explanation. Raw scores, thresholds, and checkpoint identifiers are
collapsed under Technical details. Training history and dataset sizes are in
project documentation, not the main product flow. No uncalibrated percentage
is presented as a reliable manipulation probability.

Implemented:

- Video selection, playback and actual spatial inference through the existing CLI.
- Nonempty/size/extension checks, a single analysis worker and processing states.
- Real computed model results, no-face abstention, invalid-video error recovery.
- A chart of sampled facial scores, clickable samples and synchronized playhead.
- Other branches marked unavailable, with no fabricated evidence or scores.
- Analysis JSON download exactly matching the result shown by the interface.
- Responsive mobile layout; source text is inserted using textContent.

Start from the project root:

```bash
/workspace/.venvs/fakeout/bin/python app/server.py
```

Then visit http://127.0.0.1:8765 on the same machine. This cloud-local address
does not refer to the user's Mac. The Mac bundle includes `bash mac/demo.sh`
for a local launch, the earlier validated spatial checkpoint and known sample
videos. It does not require the 10.8 GB training-data archive for the demo.

Only the earlier evaluated Deepfakes/c23 spatial model is used for this preview.
Its scope and limitations are documented here rather than added to the main
interface. Changing the checkpoint does not establish that it has been evaluated
or that its scores are calibrated. The still-training full-data checkpoint must
not be presented as the finished validated system.

Verification:

- Six HTTP boundary checks passed: readiness, missing jobs, invalid extensions,
  empty/oversized uploads, single-job admission and result identity.
- Chromium/Playwright exercised actual upload and inference on original417,
  manipulated417_496, a generated no-face video and corrupted MP4 data.
- Scores and labels matched actual inference JSON; sample seeking and exported
  JSON were checked. No-face input was inconclusive, with no invented score.
- The final dark layout was separately checked using those exact computed
  results for the same videos. No mock scores were used. All three result
  states, hidden technical details, absence of training details in the main
  view, sample seeking, downloads and mobile overflow checks passed.

Artifacts: `runs/app_preview_verification_v1/browser_verification.json` and
`runs/app_preview_verification_v2/browser_verification.json`, plus actual browser
screenshots. The check scripts are retained under
`/workspace/.setup/fakeout/app-review/`.

Remaining: richer processing progress, frame/crop overlays, actual spatial
explanations, temporal tracks/analysis, frequency/motion branches, fusion,
calibration where justified and a downloadable human-readable report.
This initial local server is not a public hosted deployment.
