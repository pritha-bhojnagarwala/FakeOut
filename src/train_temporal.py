"""Train an eight-sample recurrent classifier on tracked FF++ crops using frozen spatial embeddings."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .face_tracking import FaceTracker
from .full_ffpp import digest, write_json
from .spatial import SpatialModel, choose_device, load_checkpoint
from .spatial_data import validate_manifest
from .train_full_spatial import Crops, balanced_video_bce, sample_loss_weights, summarize

WINDOW = 8
MINIMUM = 3


def tracked_windows(root, videos, samples):
    """Make nonoverlapping windows from contiguous samples of one track."""
    by_video = defaultdict(dict)
    for index, sample in enumerate(samples):
        by_video[sample['video_id']][sample['frame_index']] = index
    windows, owners = [], []
    for video in videos:
        tracker = FaceTracker()
        frames = json.loads((root / video['preprocessing_manifest']).read_text())['frames']
        segments = defaultdict(list)
        previous_steps = {}
        indices = by_video[video['video_id']]
        for step, frame in enumerate(frames):
            detections = [d for d in frame['detections'] if d['crop_status'] == 'saved']
            tracks = tracker.update([d['crop_bbox_xywh'] for d in detections])
            index = indices.get(frame['frame_index'])
            if index is None:
                continue
            crop_name = Path(samples[index]['crop_path']).name
            track, = [track for detection, track in zip(detections, tracks, strict=True)
                      if detection['crop_path'] == crop_name]
            if previous_steps.get(track) != step - 1:
                segments[track].append([])
            segments[track][-1].append(index)
            previous_steps[track] = step
        for track_segments in segments.values():
            for segment in track_segments:
                for offset in range(0, len(segment), WINDOW):
                    window = segment[offset:offset + WINDOW]
                    if len(window) >= MINIMUM:
                        windows.append(window)
                        owners.append(video)
    return windows, owners


class TemporalModel(nn.Module):
    def __init__(self, architecture='gru'):
        super().__init__()
        # 49 LSTM units give 110,398 parameters versus 111,041 for the 64-unit GRU.
        if architecture == 'lstm':
            self.lstm = nn.LSTM(512, 49, batch_first=True)
            self.head = nn.Linear(49, 1)
        else:
            self.gru = nn.GRU(512, 64, batch_first=True)
            self.head = nn.Linear(64, 1)
        self.architecture = architecture

    def forward(self, sequences, lengths):
        recurrent = self.lstm if self.architecture == 'lstm' else self.gru
        features, _ = recurrent(sequences)
        last = features[torch.arange(len(lengths), device=features.device), lengths - 1]
        return self.head(last).squeeze(-1)


def build_dataset(embeddings, windows, owners):
    lengths = torch.tensor([len(window) for window in windows])
    indices = torch.tensor([window + [window[-1]] * (WINDOW - len(window)) for window in windows])
    labels = torch.tensor([v['label'] for v in owners], dtype=torch.float32)
    weights = sample_loss_weights(owners, owners)
    return TensorDataset(embeddings[indices], lengths, labels, weights)


def pooled_rows(owners, scores):
    by_video = defaultdict(list)
    for video, score in zip(owners, scores, strict=True):
        by_video[video['video_id']].append(float(score))
    unique = {v['video_id']: v for v in owners}
    return [{**unique[key], 'score': float(np.mean(values))} for key, values in by_video.items()]


def compare_at_budget(rows, budget):
    negatives = sorted((v['score'] for v in rows if v['label'] == 0), reverse=True)
    threshold = math.nextafter(negatives[budget], math.inf)
    return summarize(rows, threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--architecture', choices=('gru', 'lstm'), default='gru')
    parser.add_argument('--encoder', choices=('spatial', 'imagenet'), default='spatial')
    args = parser.parse_args()
    run = args.spatial_run
    output = args.output
    config = json.loads((run / 'config.json').read_text())
    lock_path = run / 'selection_lock.json'
    assert digest(lock_path) == (run / 'selection_lock.sha256').read_text().strip()
    lock = json.loads(lock_path.read_text())
    checkpoint = run / 'selected.pt'
    manifest_path = Path(config['manifest'])
    assert digest(checkpoint) == lock['selected_checkpoint_sha256']
    assert digest(manifest_path) == lock['manifest_sha256']
    assert digest(Path(config['protocol'])) == config['protocol_sha256']
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_holdout=True)
    output.mkdir(parents=True)
    torch.manual_seed(2026)
    torch.set_num_threads(4)
    device = choose_device('mps')
    spatial, _ = load_checkpoint(checkpoint, device)
    encoder = spatial
    encoder_sha256 = lock['selected_checkpoint_sha256']
    if args.encoder == 'imagenet':
        hub = Path(__file__).resolve().parent.parent / 'data/cache/torch/hub'
        weights = hub / 'checkpoints/resnet18-f37072fd.pth'
        encoder_sha256 = digest(weights)
        if encoder_sha256 != 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
            raise ValueError('ImageNet ResNet18 weights do not match the expected checksum')
        torch.hub.set_dir(str(hub))
        # Preserve the GRU initialization and shuffle seed across encoder choices.
        with torch.random.fork_rng(devices=[]):
            encoder = SpatialModel(pretrained=True).to(device).eval()
    datasets, owners, coverage = {}, {}, {}
    for split in ('train', 'val'):
        videos = [v for v in manifest['videos'] if v['split'] == split]
        samples = [s for s in manifest['samples'] if s['split'] == split]
        windows, owners[split] = tracked_windows(manifest_path.parent, videos, samples)
        coverage[split] = {'videos': len(videos), 'videos_with_windows': len({v['video_id'] for v in owners[split]}),
                           'windows': len(windows), 'sample_interval_seconds': manifest['interval_seconds']}
        print(split, coverage[split], flush=True)
        features, scores = [], []
        loader = DataLoader(Crops(manifest_path.parent, samples), batch_size=32)
        with torch.inference_mode():
            for step, (images, _, _) in enumerate(loader):
                images = images.to(device)
                embeddings = encoder.encode(images)
                if split == 'val':
                    spatial_embeddings = embeddings if encoder is spatial else spatial.encode(images)
                    scores.extend(spatial.classifier(spatial_embeddings).squeeze(-1).sigmoid().cpu().tolist())
                features.append(embeddings.cpu())
                if (step + 1) % 500 == 0:
                    print(split, min((step+1)*32, len(samples)), '/', len(samples), 'crops encoded', flush=True)
        datasets[split] = build_dataset(torch.cat(features), windows, owners[split])
        if split == 'val':
            by_id = {v['video_id']: v for v in videos}
            covered = {v['video_id'] for v in owners[split]}
            baseline = [r for r in pooled_rows([by_id[s['video_id']] for s in samples], scores)
                        if r['video_id'] in covered]
    budget = sum(r['label'] == 0 and r['score'] >= lock['threshold'] for r in baseline)
    assert budget > 0
    model = TemporalModel(args.architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    train = DataLoader(datasets['train'], batch_size=128, shuffle=True)
    validation = DataLoader(datasets['val'], batch_size=128)
    best_loss, best_rows, best_epoch = math.inf, [], 0
    history = []
    for epoch in range(1, 13):
        model.train()
        for sequences, lengths, labels, weights in train:
            optimizer.zero_grad()
            logits = model(sequences, lengths)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels, weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        probabilities = []
        with torch.no_grad():
            for sequences, lengths, _, _ in validation:
                probabilities.extend(model(sequences, lengths).sigmoid().tolist())
        rows = pooled_rows(owners['val'], probabilities)
        loss = balanced_video_bce(rows)
        history.append({'epoch': epoch, 'validation_bce': loss})
        print('Epoch', epoch, 'validation BCE', loss, flush=True)
        if loss < best_loss:
            best_loss, best_rows, best_epoch = loss, rows, epoch
            torch.save({'epoch': epoch, 'architecture': args.architecture, 'model_state_dict': model.state_dict(), 'window': WINDOW,
                        'spatial_checkpoint_sha256': lock['selected_checkpoint_sha256'],
                        'encoder': args.encoder, 'encoder_sha256': encoder_sha256}, output / 'best.pt')
        if epoch - best_epoch >= 3:
            break
    temporal_metrics = compare_at_budget(best_rows, budget)
    threshold = temporal_metrics['overall']['threshold']
    spatial_flags = {r['video_id'] for r in baseline if r['label'] == 0 and r['score'] >= lock['threshold']}
    temporal_flags = {r['video_id'] for r in best_rows if r['label'] == 0 and r['score'] >= threshold}
    write_json(output / 'report.json', {
        'split': 'val', 'architecture': args.architecture, 'encoder': args.encoder,
        'encoder_sha256': encoder_sha256, 'shared_spatial_false_positives': len(spatial_flags & temporal_flags),
        'parameters': sum(p.numel() for p in model.parameters()), 'coverage': coverage, 'window_size': WINDOW, 'minimum_window_size': MINIMUM,
        'selected_epoch': best_epoch, 'history': history, 'matched_false_positive_count': budget,
        'spatial': summarize(baseline, lock['threshold']), 'temporal': temporal_metrics,
        'manifest_sha256': lock['manifest_sha256'], 'spatial_checkpoint_sha256': lock['selected_checkpoint_sha256'],
    })


if __name__ == '__main__':
    main()
