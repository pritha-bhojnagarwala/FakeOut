# Research mouth encoder

The official LRW-pretrained visual speech checkpoint is resnet18_mstcn_video.pth.
It uses a 3D convolutional frontend and ResNet18, with no FF++ forgery training.
The encoder is frozen for our comparison; our own classifier learns from the
locked FF++ train partition plus the specified genuine LAV-DF train sample.

Source, upstream commit and checksum are recorded in provenance.json.
The authors' code and research-use license are retained in
third_party/lipreading. This is a local research prototype/comparison, not a
commercial model release. Our MediaPipe eye-line mouth alignment differs from
the upstream mean-face alignment; no LipForensics reproduction is claimed.
