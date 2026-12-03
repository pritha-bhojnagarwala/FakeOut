"""Frozen LRW speech-pretrained mouth encoder for a separate research comparison.

Upstream: mpc001/Lipreading_using_Temporal_Convolutional_Networks (research-only
license retained in third_party/lipreading/LICENSE). No FF++ detector weights.
"""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/'models/lipreading/resnet18_mstcn_video.pth'


def load_encoder(device='mps'):
    sys.path.insert(0, str(ROOT/'third_party/lipreading'))
    from lipreading.model import Lipreading
    model = Lipreading(modality='video', backbone_type='resnet', relu_type='swish',
        extract_feats=True, tcn_options={'num_layers': 4, 'kernel_size': [3, 5, 7],
            'dropout': .2, 'dwpw': False, 'width_mult': 1})
    state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)['model_state_dict']
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)


def encode(model, clips, device='mps'):
    # Match the official evaluation intensity normalization and 88x88 crop.
    values = (np.asarray(clips, dtype='float32')[:, :, 4:92, 4:92]/255.-.421)/.165
    with torch.inference_mode():
        embeddings = model(torch.from_numpy(values[:, None]).to(device), [29]*len(values)).cpu().numpy()
    return np.concatenate((embeddings.mean(1), embeddings.std(1)), axis=1).astype('float32')
