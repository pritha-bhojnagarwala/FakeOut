# Vendored visual-speech runtime

This folder retains the Python `lipreading/` runtime and license from
[mpc001/Lipreading_using_Temporal_Convolutional_Networks](https://github.com/mpc001/Lipreading_using_Temporal_Convolutional_Networks),
commit `0cc99fab046bd959578f2baac52e654746da4825`.

FakeOut uses its frozen LRW-pretrained visual-speech encoder as input to a
separate learned mouth-movement check. The runtime Python files are retained
unchanged because model metadata verifies their checksums. Upstream datasets,
sample media, training scripts and preprocessing resources are not needed for
FakeOut inference and are omitted.

See [LICENSE](LICENSE) for the upstream research-use conditions and
[model provenance](../../models/lipreading/provenance.json) for the official
weight source and checksum. This is a research prototype, not a reproduction
of LipForensics or a commercial model release.
