"""Fine-tune ImageNet ResNet18 layer4 with a GRU on FF++ face tracks."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .full_ffpp import digest, write_json
from .spatial import SpatialModel, choose_device
from .spatial_data import validate_manifest
from .train_full_spatial import Crops, balanced_video_bce, sample_loss_weights, summarize
from .train_temporal import TemporalModel, compare_at_budget, pooled_rows, tracked_windows


class Windows(Dataset):
    def __init__(self, crops, windows, owners):
        self.crops, self.windows, self.owners = crops, windows, owners
        self.weights = sample_loss_weights(owners, owners)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return ([self.crops[i][0] for i in self.windows[index]],
                self.owners[index]['label'], self.weights[index])


def collate(rows):
    frames, labels, weights = zip(*rows)
    lengths = [len(window) for window in frames]
    return (torch.stack([image for window in frames for image in window]), lengths,
            torch.tensor(labels, dtype=torch.float32), torch.stack(weights))


def sequence_logits(encoder, gru, images, lengths):
    embeddings = encoder.encode(images)
    padded = nn.utils.rnn.pad_sequence(embeddings.split(lengths), batch_first=True)
    return gru(padded, torch.tensor(lengths, device=images.device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial-run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch size must be positive')
    config = json.loads((args.spatial_run / 'config.json').read_text())
    baseline = json.loads(args.baseline.read_text())
    manifest_path = Path(config['manifest'])
    manifest_hash = digest(manifest_path)
    if (baseline['split'] != 'val' or manifest_hash != baseline['manifest_sha256']
            or manifest_hash != config['manifest_sha256']
            or digest(Path(config['protocol'])) != config['protocol_sha256']):
        raise ValueError('Dataset does not match the comparison run')
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_holdout=True)
    hub = Path(__file__).resolve().parent.parent / 'data/cache/torch/hub'
    weights_hash = digest(hub / 'checkpoints/resnet18-f37072fd.pth')
    if weights_hash != 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
        raise ValueError('Unexpected ImageNet weights')
    torch.hub.set_dir(str(hub))
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    device = choose_device('mps')
    args.output.mkdir(parents=True)
    write_json(args.output / 'config.json', {
        'seed': 2026, 'device': str(device), 'batch_size': args.batch_size,
        'manifest_sha256': manifest_hash, 'imagenet_weights_sha256': weights_hash,
        'baseline_report_sha256': digest(args.baseline), 'warmup_epochs': 1,
        'encoder_lr': 3e-5, 'gru_lr': .001, 'max_epochs': 12, 'patience': 3,
    })
    datasets = {}
    for split in ('train', 'val'):
        videos = [v for v in manifest['videos'] if v['split'] == split]
        samples = [s for s in manifest['samples'] if s['split'] == split]
        windows, owners = tracked_windows(manifest_path.parent, videos, samples)
        coverage = {'videos': len(videos), 'videos_with_windows': len({v['video_id'] for v in owners}),
                    'windows': len(windows), 'sample_interval_seconds': manifest['interval_seconds']}
        if coverage != baseline['coverage'][split]:
            raise ValueError(f'{split} coverage differs from the GRU baseline')
        datasets[split] = Windows(Crops(manifest_path.parent, samples), windows, owners)
        print(split, coverage, flush=True)
    train = DataLoader(datasets['train'], batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val = DataLoader(datasets['val'], batch_size=args.batch_size, collate_fn=collate)

    encoder = SpatialModel(pretrained=True, fine_tune_last_block=True).to(device)
    gru = TemporalModel().to(device)
    layer4 = list(encoder.encoder.layer4.parameters())
    parameters = layer4 + list(gru.parameters())
    optimizer = torch.optim.AdamW([{'params': layer4, 'lr': 3e-5},
                                  {'params': gru.parameters(), 'lr': .001}])
    best_loss, best_epoch, history = math.inf, 0, []
    for epoch in range(1, 13):
        warmup = epoch == 1
        for parameter in layer4:
            parameter.requires_grad_(not warmup)
        encoder.train(not warmup)
        gru.train()
        print(f'Epoch {epoch}: {"GRU warmup" if warmup else "joint layer4 + GRU fine-tuning"}', flush=True)
        for step, (images, lengths, labels, weights) in enumerate(train):
            optimizer.zero_grad()
            logits = sequence_logits(encoder, gru, images.to(device), lengths)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.to(device), weight=weights.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            optimizer.step()
            if step % 100 == 0:
                print(f'Epoch {epoch} step {step}/{len(train)} loss {loss.item():.4f}', flush=True)
        encoder.eval()
        gru.eval()
        scores = []
        with torch.inference_mode():
            for images, lengths, _, _ in val:
                scores.extend(sequence_logits(encoder, gru, images.to(device), lengths).sigmoid().cpu().tolist())
        rows = pooled_rows(datasets['val'].owners, scores)
        loss = balanced_video_bce(rows)
        if not math.isfinite(loss):
            raise ValueError('Nonfinite validation loss')
        metrics = compare_at_budget(rows, baseline['matched_false_positive_count'])
        history.append({'epoch': epoch, 'validation_bce': loss, 'metrics': metrics})
        print(f'Epoch {epoch} validation BCE {loss:.6f}, miss rate {metrics["overall"]["false_negative_rate"]:.2%}', flush=True)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            torch.save({'epoch': epoch, 'encoder': encoder.encoder.state_dict(), 'gru': gru.state_dict(),
                        'threshold': metrics['overall']['threshold']}, args.output / 'best.pt')
        write_json(args.output / 'report.json', {
            'split': 'val', 'status': 'training', 'selected_epoch': best_epoch, 'history': history,
            'baseline_gru': baseline['temporal'], 'joint_gru': history[best_epoch - 1]['metrics'],
        })
        if epoch - best_epoch >= 3:
            break
    report = json.loads((args.output / 'report.json').read_text())
    report['status'] = 'complete'
    write_json(args.output / 'report.json', report)


if __name__ == '__main__':
    main()
