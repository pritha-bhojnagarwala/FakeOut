# Application and frozen model dependencies

This directory holds the deployed analysis pipeline and its imported helpers.
There are 56 existing modules plus the package initializer. The 122 separate
training, evaluation and later-experiment modules are in [`research/`](../research/).

Some retained files have `train_` names because inference imports their model
classes, feature definitions or shared utilities. Five additional files are
retained because frozen model metadata checks their exact bytes:

- `calibrate_anchored_release.py`
- `predict_improved.py`
- `train_anchored_fusion.py`
- `train_improvement_fusion.py`
- `train_retention_fusion.py`

Their presence does not mean the website trains models during analysis.
Deleting them would break the existing integrity chain. The reorganisation
preserves their contents and all deployed scorer modules unchanged.

`__init__.py` extends module lookup to `research/` so historical commands using
`python -m src.<experiment>` and existing imports retain their module names.
Research code is loaded only when an entry point or import requests it.
