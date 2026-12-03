"""Measure a training-only batch on the actual local hardware; no test scores."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from src.spatial import SpatialModel, choose_device
from src.train_full_spatial import Crops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT/'data/spatial/full_local_v1')
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--steps', type=int, default=5)
    args = parser.parse_args()
    if min(args.batch_size, args.steps) < 1:
        raise ValueError('Positive batch size and step count required')
    device = choose_device(args.device)
    torch.set_num_threads(4); torch.manual_seed(2026); random.seed(2026)
    torch.hub.set_dir(str(ROOT / 'data/cache/torch/hub'))
    manifest = json.loads((args.data_root / 'manifest.json').read_text())
    samples = [s for s in manifest['samples'] if s['split'] == 'train'][:args.batch_size]
    dataset = Crops(args.data_root, samples, augment=True)
    model = SpatialModel(pretrained=True, fine_tune_last_block=True).to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    trainable = [p for p in model.parameters() if p.requires_grad]
    times = []
    for step in range(args.steps + 2):
        started = time.perf_counter()
        rows = [dataset[i] for i in range(len(dataset))]
        images = torch.stack([r[0] for r in rows]).to(device)
        labels = torch.tensor([r[1] for r in rows], dtype=torch.float32, device=device)
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images), labels)
        loss.backward()
        if not torch.isfinite(loss) or not torch.stack([torch.isfinite(p.grad).all() for p in trainable]).all():
            raise RuntimeError('Nonfinite MPS training diagnostic')
        torch.nn.utils.clip_grad_norm_(trainable, 5.)
        optimizer.step()
        if device.type == 'mps':
            torch.mps.synchronize()
        if step >= 2:
            times.append(time.perf_counter() - started)
    seconds = sum(times) / len(times)
    result = {'device': str(device), 'batch_size': len(samples), 'seconds_per_training_batch': seconds,
              'images_per_second': len(samples) / seconds,
              'estimated_training_only_minutes_per_epoch': 47962 / len(samples) * seconds / 60,
              'validation_and_checkpoint_time_not_included': True,
              'caveat': 'Short benchmark; sustained thermal throttling and data loading can change long-run performance.',
              'test_videos_read': 0, 'diagnostic_weights_discarded': True}
    if device.type == 'mps':
        result['mps_allocated_bytes'] = torch.mps.current_allocated_memory()
    out = ROOT / 'runs/mps_benchmark.json'; out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
