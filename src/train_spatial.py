"""Train a frozen ImageNet ResNet18 encoder plus a binary spatial head."""
import argparse
import copy
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score

from .spatial import SpatialModel, choose_device, load_checkpoint
from .spatial_data import FaceCropDataset, validate_manifest


def binary_metrics(labels, scores, threshold=.5):
    labels, scores = np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)
    if not len(labels):
        return {'status': 'unavailable', 'count': 0}
    predictions = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary', zero_division=0)
    return {'status': 'computed', 'count': len(labels), 'threshold': threshold,
            'accuracy': float(accuracy_score(labels, predictions)), 'precision': float(precision),
            'recall': float(recall), 'f1': float(f1),
            'confusion_matrix_true_rows_predicted_columns_0_1': confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
            'roc_auc': float(roc_auc_score(labels, scores)) if len(set(labels.tolist())) == 2 else None}


def metrics_for_split(dataset, scores, threshold=.5):
    by_video = {}
    for sample, score in zip(dataset.samples, scores, strict=True):
        record = by_video.setdefault(sample['video_id'], {'label': sample['label'], 'scores': []})
        record['scores'].append(float(score))
    videos = [{'video_id': key, 'label': value['label'], 'score': float(np.mean(value['scores'])),
               'crops': len(value['scores'])} for key, value in sorted(by_video.items())]
    return {'crop_level': binary_metrics([s['label'] for s in dataset.samples], scores, threshold),
            'video_level': binary_metrics([v['label'] for v in videos], [v['score'] for v in videos], threshold),
            'videos': videos,
            'unavailable_videos': [{'video_id': v['video_id'], 'label': v['label'], 'reason': 'no usable primary-face crops'}
                                   for v in dataset.manifest['videos']
                                   if v['split'] == dataset.split and v['video_id'] not in by_video],
            'note': 'Crop observations are correlated within a video. Scores are uncalibrated. Videos with no usable crops are unavailable, not classified.'}


def cache_features(model, dataset, device, batch_size):
    features, labels = [], []
    model.eval()
    for images, targets, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        with torch.no_grad():
            embeddings = model.encode(images.to(device)).cpu()
        if not torch.isfinite(embeddings).all():
            raise RuntimeError('Nonfinite image features')
        features.append(embeddings)
        labels.append(targets.float())
    if not features:
        return torch.empty((0, 512)), torch.empty(0)
    return torch.cat(features), torch.cat(labels)


def sanity_checks(model, features, labels, device):
    indices = torch.cat([torch.where(labels == label)[0][:2] for label in [0, 1]])
    x, y = features[indices].to(device), labels[indices].to(device)
    head = copy.deepcopy(model.classifier).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.02, weight_decay=0)
    initial = head.weight.detach().clone()
    criterion = nn.BCEWithLogitsLoss()
    initial_loss = float(criterion(head(x).squeeze(-1), y).detach())
    finite_gradients = False
    for step in range(400):
        optimizer.zero_grad()
        logits = head(x).squeeze(-1)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite sanity-check loss')
        loss.backward()
        finite_gradients = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in head.parameters())
        if not finite_gradients:
            raise RuntimeError('Missing or nonfinite gradients')
        optimizer.step()
        with torch.no_grad():
            final_loss = float(criterion(head(x).squeeze(-1), y))
            accuracy = float(((head(x).squeeze(-1) >= 0) == y.bool()).float().mean())
        if final_loss < .05 and accuracy == 1.:
            break
    changed = not torch.equal(initial, head.weight.detach())
    passed = changed and finite_gradients and final_loss < .05 and accuracy == 1.
    result = {'passed': passed, 'steps': step+1, 'training_samples': len(indices),
              'initial_bce': initial_loss, 'final_bce': final_loss,
              'training_accuracy': accuracy, 'finite_gradients': finite_gradients,
              'optimizer_changed_weights': changed,
              'interpretation': 'Implementation sanity check only: fitting four training crops does not measure generalization.'}
    if not passed:
        raise RuntimeError('Tiny-subset overfitting failed: ' + json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true', help='Explicit training-only run; cannot claim validation/test performance.')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=.01)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    args = parser.parse_args()
    started = time.perf_counter()
    if args.epochs <= 0 or args.batch_size <= 0 or args.threads <= 0 or args.learning_rate <= 0:
        raise ValueError('Epochs, batch size, threads and learning rate must be positive')
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_holdout=not args.pilot)
    if not args.pilot and manifest['pilot_training_only']:
        raise ValueError('A pilot dataset cannot support a held-out training run')
    if args.pilot and any(v['split'] != 'train' for v in manifest['videos']):
        raise ValueError('--pilot requires an all-training dataset to avoid touching held-out data')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new run directory; previous experiments are preserved')
    output.mkdir(parents=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.hub.set_dir(str(Path(__file__).resolve().parent.parent / 'data/cache/torch/hub'))
    device = choose_device(args.device)
    print('Device:', device, flush=True)
    datasets = {split: FaceCropDataset(manifest_path, split) for split in ['train', 'val', 'test']}
    model = SpatialModel(pretrained=True).to(device)
    train_features, train_labels = cache_features(model, datasets['train'], device, args.batch_size)
    print('Training crops:', len(train_labels), 'class counts:', [(int(label), int((train_labels == label).sum())) for label in [0, 1]], flush=True)
    # Test images are not read until after model selection is complete.
    val_features, val_labels = cache_features(model, datasets['val'], device, args.batch_size) if not args.pilot else (torch.empty((0,512)), torch.empty(0))
    torch.save({'features': train_features, 'labels': train_labels,
                'samples': datasets['train'].samples}, output / 'training_features.pt')
    images, targets, _ = next(iter(DataLoader(datasets['train'], batch_size=min(args.batch_size, len(datasets['train'])))))
    with torch.no_grad():
        logits = model(images.to(device))
    assert logits.shape == (len(images),) and torch.isfinite(logits).all()
    sanity = sanity_checks(model, train_features, train_labels, device)
    sanity['forward_pass_shape'] = list(logits.shape)
    (output / 'sanity_checks.json').write_text(json.dumps(sanity, indent=2) + '\n')
    print('Sanity checks:', json.dumps(sanity), flush=True)
    # Each crop contributes equally; pos_weight uses training labels only.
    pos_weight = float((train_labels == 0).sum() / (train_labels == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    x, y = train_features.to(device), train_labels.to(device)
    vx, vy = val_features.to(device), val_labels.to(device)
    config = {'seed': args.seed, 'device': str(device), 'threads': args.threads,
              'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': args.learning_rate,
              'weight_decay': 1e-4, 'positive_class_weight': pos_weight,
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'pretrained_weights': 'torchvision ResNet18 IMAGENET1K_V1',
              'frozen_encoder': True, 'augmentation': 'none',
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'total_parameters': sum(p.numel() for p in model.parameters()),
              'pretrained_weights_sha256': hashlib.sha256(
                  (Path(torch.hub.get_dir()) / 'checkpoints/resnet18-f37072fd.pth').read_bytes()).hexdigest(),
              'normalization': {'mean': [.485,.456,.406], 'std': [.229,.224,.225]},
              'input_size': 224, 'score_calibration': 'uncalibrated',
              'split_counts': {
                  split: {'videos': sum(v['split'] == split for v in manifest['videos']),
                          'source_groups': len({v['group_id'] for v in manifest['videos'] if v['split'] == split}),
                          'crops': len(datasets[split]),
                          'class_crop_counts': {str(label): sum(s['label'] == label for s in datasets[split].samples) for label in [0, 1]}}
                  for split in ['train', 'val', 'test']},
              'source_sha256': {
                  name: hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
                  for name in ['train_spatial.py', 'spatial.py', 'spatial_data.py', 'video_utils.py']},
              'versions': {name: importlib.metadata.version(name) for name in ['torch','torchvision','numpy']}}
    history, best_loss, selected_epoch = [], float('inf'), 0
    generator = torch.Generator().manual_seed(args.seed)
    checkpoint_path = output / ('pilot.pt' if args.pilot else 'best.pt')
    for epoch in range(1, args.epochs+1):
        model.train()
        indices = torch.randperm(len(y), generator=generator)
        for chunk in indices.split(args.batch_size):
            chunk = chunk.to(device)
            optimizer.zero_grad()
            loss = criterion(model.classifier(x[chunk]).squeeze(-1), y[chunk])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.classifier.parameters()):
                raise RuntimeError('Nonfinite training gradients')
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_logits = model.classifier(x).squeeze(-1)
            train_loss = float(criterion(train_logits, y))
            val_loss = float(criterion(model.classifier(vx).squeeze(-1), vy)) if len(vy) else None
            train_accuracy = float(((train_logits >= 0) == y.bool()).float().mean())
        history.append({'epoch': epoch, 'train_loss': train_loss, 'train_accuracy': train_accuracy, 'validation_loss': val_loss})
        # A pilot keeps the final epoch; it does not pretend training loss is validation.
        improved = not args.pilot and val_loss < best_loss
        save = (epoch == args.epochs) if args.pilot else improved
        if save:
            selected_epoch = epoch
            best_loss = val_loss if val_loss is not None else train_loss
            torch.save({'schema_version': 1, 'architecture': 'resnet18_frozen_imagenet_linear',
                        'model_state_dict': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'optimizer_state_dict': optimizer.state_dict(), 'config': config,
                        'epoch': epoch, 'pilot_training_only': args.pilot, 'decision_threshold': .5,
                        'detector': {'model': DEFAULT_MODEL_NAME, 'score_threshold': manifest['detection_threshold'],
                                     'interval_seconds': manifest['interval_seconds'],
                                     'max_detection_size': manifest.get('detection_input_max_side')},
                        'face_selection': manifest['face_selection']}, checkpoint_path)
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f'Epoch {epoch}: train BCE={train_loss:.5f}, training accuracy={train_accuracy:.3f}, val BCE={val_loss}', flush=True)
    loaded, checkpoint = load_checkpoint(checkpoint_path, device)
    # Reloaded full-image predictions must match the feature/head path.
    expected = loaded.classifier(train_features[:len(images)].to(device)).squeeze(-1)
    with torch.no_grad():
        reloaded = loaded(images.to(device))
    torch.testing.assert_close(reloaded, expected, rtol=1e-4, atol=1e-5)
    evaluation = {}
    for split in ['train', 'val', 'test']:
        dataset = datasets[split]
        if args.pilot and split != 'train':
            evaluation[split] = {'status': 'unavailable', 'reason': 'Training-only pilot; no independent source groups available.'}
            continue
        if split == 'train':
            features, labels = train_features, train_labels
        elif split == 'val':
            features, labels = val_features, val_labels
        else:
            features, labels = cache_features(loaded, dataset, device, args.batch_size)
        with torch.no_grad():
            scores = torch.sigmoid(loaded.classifier(features.to(device)).squeeze(-1)).cpu().tolist()
        evaluation[split] = metrics_for_split(dataset, scores)
    report = {'status': 'pilot_training_only' if args.pilot else 'held_out_evaluation',
              'checkpoint': checkpoint_path.name, 'selected_epoch': selected_epoch,
              'selection': 'final configured epoch, no validation' if args.pilot else 'lowest validation BCE',
              'checkpoint_reload_verified': True, 'config': config, 'sanity_checks': sanity,
              'elapsed_seconds_before_plotting': time.perf_counter() - started,
              'evaluation': evaluation, 'history': history,
              'limitations': ['This is a frozen-pretrained-encoder spatial baseline, not four-branch detection.',
                              'Face scores and mean video scores are uncalibrated.',
                              'Largest-face training assumes the manipulated subject is the primary face.',
                              'A single related video pair cannot establish generalization.' if args.pilot else
                              'This small Deepfakes/c23 subset uses a custom source-group split, not the official FF++ benchmark split.',
                              'Source groups are separated; identity-disjointness across different source IDs has not been established.']}
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    ax.plot([r['epoch'] for r in history], [r['train_loss'] for r in history], label='Training BCE')
    if not args.pilot:
        ax.plot([r['epoch'] for r in history], [r['validation_loss'] for r in history], label='Validation BCE')
    ax.set(xlabel='Epoch', ylabel='BCE loss', title='Training-only pilot' if args.pilot else 'Spatial baseline')
    ax.legend(); fig.tight_layout(); fig.savefig(output / 'loss.png'); plt.close(fig)
    print('Completed:', checkpoint_path, flush=True)
    print(json.dumps(evaluation, indent=2), flush=True)


DEFAULT_MODEL_NAME = 'face_detection_yunet_2026may.onnx'

if __name__ == '__main__':
    main()
