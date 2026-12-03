# Training, evaluation and experiment history

This directory holds the 122 research modules separated from the deployed
application. They include dataset preparation, branch training, evaluation,
and the v6/v7 campaigns that were not promoted to the website.

- `campaign6_*`, `campaign7_*`: later controlled comparisons and diagnostics.
- `train_*`: training entry points that the deployed runtime does not import.
- `evaluate_*`, `compare_*`, `ablate_*`: evaluations and comparisons.
- `prepare_*`, `download_*`, `extract_*`: data and feature preparation.
- Other modules support the experiments and their reports.

The files were moved without editing their contents. `layout.json` records the
inventory, hashes, runtime imports and frozen-integrity dependencies retained
in `src/`. No experiment records or model outputs were deleted.

## Existing entry points

Run research commands from the project root using their existing module names,
for example:

```bash
.venv-mac/bin/python -m src.prepare_full_ffpp --help
```

The `src` package provides compatibility lookup into this folder. This also
preserves the old module names used by serialized objects and existing tests.
Do not assume all research entry points support `--help`: some campaign scripts
start work directly when invoked.

Historical runs still require their original datasets, protocol manifests and
artifact dependencies. Some research code and frozen metadata refer to literal
old `src/` file paths; those historical source-hash/path checks are not rewritten
by moving files. Reproducing such a run requires restoring the recorded source
layout, rather than changing the old lock or treating it as a new experiment.
Create a separate workspace from the unchanged modules:

```bash
.venv-mac/bin/python tools/research_workspace.py --output /tmp/fakeout-research
cd /tmp/fakeout-research
.venv-mac/bin/python -m src.prepare_full_ffpp --help
```

Choose a new directory outside the project. The helper copies the modules back
to their historical `src/` locations and shares the existing environment,
datasets, models, vendored runtime and `runs/` directory using symbolic links. Research scripts
can write into those shared runs, so existing protocol locks and output-folder
rules still apply. It does not start training or evaluation by itself. The
original source snapshot is also retained locally under
`runs/maintenance/source-layout-before-split.zip`.

For the course demonstration, follow the root README and `mac/demo.sh`. The
portable inference bundle checks the actual application sources; it does not
require this research directory to run analysis.
