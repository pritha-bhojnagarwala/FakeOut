# Inference release verification

Checked on 3 December 2026 on native Apple Silicon macOS with Python 3.11.17.

- Preserved the existing GitHub `main` history and prepared the current application source alongside it.
- Installed the pinned root requirements into a new virtual environment, separate from the development environment. `pip check` reported no broken requirements.
- Installed the inference archive into a checkout without the development datasets or training outputs. The 34 exported files include only selected model dependencies and a retained upstream license notice.
- Loaded the complete retained fusion chain, spatial model, temporal selection lock and mouth-encoder integrity checks from the exported artifacts. All 712 exported learned tensors were exactly equal to their original values.
- Analysed an eight-second local dataset excerpt with the original application and the clean-checkout application. All four branch scores, available classifier scores and the headline fusion score matched within 1e-7. The excerpt and its output are not distributed.
- Verified a real upload through the fresh-install HTTP server: all four branches and fusion completed. Playback conversion and HTTP range streaming also passed.
- Ran the documented Python subset in the fresh environment: **95 passed** after the source split. Ten additional research compatibility checks also passed (105 total). The documented subset includes ten corruption, path traversal, source compatibility and overwrite-protection checks for the installer.
- Ran the documented Node component tests: **18 passed**.
- Scanned staged text and all eleven historical Git blobs for common credential patterns. No matches were found. This is a bounded pattern scan, not a guarantee against every kind of secret.
- Kept datasets, personal uploads, training caches, environments and upstream sample data out of Git. The inference archive is represented by a Git LFS pointer and is configured for publication as a verified release download after approval. Public download testing is pending publication.

The portable export changes metadata paths and dependent artifact hashes. It does not retrain models, alter tensor values, change fitted coefficients or relax source/model integrity checks. The original development artifacts remain unchanged.

These checks demonstrate inference portability for the tested platform. They do not reproduce the complete historical training process or constitute a new blind accuracy evaluation. See the README and experiment reports for model limitations and data provenance.

## Source-folder separation

The website uses 56 unchanged existing modules plus the `src` package initializer.
The other 122 modules were moved byte-for-byte to `research/`; `research/layout.json`
records their hashes. Five retained files are frozen integrity dependencies rather
than direct imports. Existing research module names resolve through compatibility
lookup, and `tools/research_workspace.py` can reconstruct the original layout for
historical source-path checks. Its restored files matched all 178 original modules
byte-for-byte.

The unpublished inference archive was repackaged with application-only source
bindings (63 files including web assets, previously 184). All 34 model payloads
were unchanged. A clean installation without `research/` completed four-branch
analysis with exactly matching branch, available classifier and fusion scores.
The same fresh dependency environment used for the earlier release check was
reused for this reorganisation check. The public release and download test remain
pending publication approval.
