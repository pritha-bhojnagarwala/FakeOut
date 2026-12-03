"""A pretrained ResNet18 spatial encoder and binary manipulation head."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class SpatialModel(nn.Module):
    def __init__(self, pretrained=False, fine_tune_last_block=False):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.classifier = nn.Linear(512, 1)
        self.fine_tune_last_block = fine_tune_last_block
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        if fine_tune_last_block:
            for parameter in self.encoder.layer4.parameters():
                parameter.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        # Earlier layers and all BatchNorm running statistics stay fixed.
        self.encoder.eval()
        if self.fine_tune_last_block:
            self.encoder.layer4.train(mode)
            for module in self.encoder.layer4.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def encode_prefix(self, images):
        """Frozen stem through layer3; safe to cache with no augmentation."""
        x = self.encoder.maxpool(self.encoder.relu(self.encoder.bn1(self.encoder.conv1(images))))
        return self.encoder.layer3(self.encoder.layer2(self.encoder.layer1(x)))

    def encode_from_prefix(self, features):
        return torch.flatten(self.encoder.avgpool(self.encoder.layer4(features)), 1)

    def forward_from_prefix(self, features):
        return self.classifier(self.encode_from_prefix(features)).squeeze(-1)

    def encode(self, images):
        return self.encoder(images)

    def forward(self, images):
        return self.classifier(self.encode(images)).squeeze(-1)


def choose_device(requested='auto'):
    if requested == 'auto':
        if torch.backends.mps.is_available():
            return torch.device('mps')
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')
    if requested == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS was requested but is unavailable')
    if requested == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    return torch.device(requested)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    architectures = {'resnet18_frozen_imagenet_linear', 'resnet18_layer4_imagenet_linear'}
    if checkpoint.get('schema_version') != 1 or checkpoint.get('architecture') not in architectures:
        raise ValueError('Unsupported spatial checkpoint')
    model = SpatialModel(pretrained=False, fine_tune_last_block=checkpoint['architecture'] == 'resnet18_layer4_imagenet_linear')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    return model, checkpoint


def checkpoint_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
