"""Train the spatial branch on all core FF++ methods, with a sealed final test.

Every training video contributes each epoch; correlated frames are capped.
Real and combined fake evidence each receive half of the loss weight, with
equal weight for each fake method. Model selection and threshold selection use
validation only. Final test scores are produced only after a lock is written.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .full_ffpp import METHODS, digest, write_json
from .spatial import SpatialModel, choose_device, load_checkpoint
from .spatial_data import image_transform, validate_manifest
from .train_spatial import binary_metrics


def capped_indices(samples, cap, seed=None):
    """Every available video, random train frames or evenly spaced eval frames."""
    grouped = defaultdict(list)
    for i, sample in enumerate(samples):
        grouped[sample['video_id']].append(i)
    rng = random.Random(seed)
    indices = []
    for key in sorted(grouped):
        values = grouped[key]
        if len(values) <= cap:
            indices.extend(values)
        elif seed is None:
            indices.extend(values[int(i)] for i in np.linspace(0, len(values) - 1, cap))
        else:
            indices.extend(sorted(rng.sample(values, cap)))
    if seed is not None:
        rng.shuffle(indices)
    return indices


def sample_loss_weights(samples, videos):
    """Equal video mass within method; 1/2 real, 1/8 each fake method."""
    by_id = {v['video_id']: v for v in videos}
    counts = defaultdict(int)
    for sample in samples:
        counts[sample['video_id']] += 1
    method_counts = defaultdict(int)
    for key in counts:
        method_counts[by_id[key]['manipulation_type']] += 1
    if set(method_counts) != set(METHODS):
        raise ValueError('Each split must contain usable crops from all five categories')
    return torch.tensor([len(samples) * (.5 if by_id[s['video_id']]['label'] == 0 else .125) /
                         method_counts[by_id[s['video_id']]['manipulation_type']] / counts[s['video_id']]
                         for s in samples], dtype=torch.float32)


class Crops(Dataset):
    def __init__(self, root, samples, augment=False, weights=None):
        self.root, self.samples = Path(root).resolve(), samples
        self.augment, self.weights = augment, weights
        self.transform = image_transform()
        self.flip = transforms.RandomHorizontalFlip()
        self.jitter = transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.05)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        path = (self.root / row['crop_path']).resolve()
        if not path.is_relative_to(self.root) or digest(path) != row['crop_sha256']:
            raise ValueError('Crop path or checksum changed: ' + str(path))
        with Image.open(path) as source:
            image = source.convert('RGB')
        if self.augment:
            image = self.jitter(self.flip(image))
            if random.random() < .5:
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG', quality=random.randint(55, 95))
                buffer.seek(0)
                with Image.open(buffer) as recompressed:
                    image = recompressed.convert('RGB')
        return self.transform(image), float(row['label']), float(self.weights[index]) if self.weights is not None else 1.


def video_rows(samples, scores, videos, minimum=3):
    grouped = defaultdict(list)
    for sample, score in zip(samples, scores, strict=True):
        grouped[sample['video_id']].append(float(score))
    result, unavailable = [], []
    for video in videos:
        values = grouped[video['video_id']]
        row = {k: video[k] for k in ['video_id', 'label', 'group_id', 'manipulation_type', 'compression']}
        row['crops'] = len(values)
        if len(values) < minimum:
            unavailable.append({**row, 'reason': 'fewer than three valid sampled faces'})
        else:
            result.append({**row, 'score': sum(values) / len(values)})
    return result, unavailable


def balanced_video_bce(rows):
    by_method = defaultdict(list)
    for row in rows:
        score = min(1 - 1e-7, max(1e-7, row['score']))
        by_method[row['manipulation_type']].append(-math.log(score if row['label'] else 1 - score))
    if set(by_method) != set(METHODS):
        raise ValueError('Validation is missing an entire category')
    return .5 * float(np.mean(by_method['youtube'])) + .125 * sum(float(np.mean(by_method[m])) for m in METHODS[1:])


def summarize(rows, threshold):
    def measure(items):
        result = binary_metrics([r['label'] for r in items], [r['score'] for r in items], threshold)
        if items:
            tn, fp = result['confusion_matrix_true_rows_predicted_columns_0_1'][0]
            fn, tp = result['confusion_matrix_true_rows_predicted_columns_0_1'][1]
            result['false_positive_rate'] = fp / (tn + fp) if tn + fp else None
            result['false_negative_rate'] = fn / (tp + fn) if tp + fn else None
            result['balanced_accuracy'] = ((tn / (tn + fp)) + (tp / (tp + fn))) / 2 if tn + fp and tp + fn else None
        return result
    result = {'overall': measure(rows), 'by_compression': {}, 'by_fake_method_with_all_reals': {}}
    for c in ['c23', 'c40']:
        result['by_compression'][c] = measure([r for r in rows if r['compression'] == c])
    for method in METHODS[1:]:
        result['by_fake_method_with_all_reals'][method] = measure([r for r in rows if r['manipulation_type'] in {'youtube', method}])
    return result


def select_threshold(rows):
    """Maximize worst category recall (real specificity + four fake recalls).

    This treats the two error directions explicitly; an all-fake classifier
    cannot win from the dataset's four-to-one class imbalance.
    """
    values = sorted({r['score'] for r in rows})
    candidates = sorted({0., .5, 1., *[(a + b) / 2 for a, b in zip(values, values[1:])]})
    best = None
    for threshold in candidates:
        recalls = []
        for method in METHODS:
            category = [r for r in rows if r['manipulation_type'] == method]
            if not category:
                raise ValueError('Threshold selection requires every category')
            recalls.append(sum((r['score'] >= threshold) == bool(r['label']) for r in category) / len(category))
        balanced = .5 * recalls[0] + .125 * sum(recalls[1:])
        rank = (min(recalls), balanced, recalls[0], -abs(threshold - .5), -threshold)
        if best is None or rank > best[0]:
            best = rank, threshold, recalls
    return {'threshold': best[1], 'category_recalls_order_youtube_then_four_methods': best[2],
            'rule': 'Maximum minimum category recall; ties balanced accuracy, real specificity, closest to .5, lower threshold.'}


def evaluate(model, dataset, videos, device, batch_size):
    scores = []
    model.eval()
    with torch.no_grad():
        for images, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
            values = model(images.to(device))
            if not torch.isfinite(values).all():
                raise RuntimeError('Nonfinite evaluation logits')
            scores.extend(torch.sigmoid(values).cpu().tolist())
    return video_rows(dataset.samples, scores, videos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--initialize-from', type=Path)
    parser.add_argument('--parent-best', type=Path)
    parser.add_argument('--verify-transfer-only', action='store_true', help='Load and verify continuation state without training or evaluating data.')
    parser.add_argument('--evaluate-final-test', action='store_true', help='Explicitly allow final evaluation after validation model selection.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        raise ValueError('Positive training settings required')
    output, manifest_path = args.output.resolve(), args.manifest.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'report.json').exists() or (output / 'selection_lock.json').exists():
        raise FileExistsError('Run already selected/evaluated; do not repeat test evaluation')
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_holdout=True)
    if len(manifest['videos']) != 10000 or manifest.get('compression') != 'c23+c40':
        raise ValueError('Expected the complete locked 10,000-video core dataset')
    # The preparation provenance is authoritative; source videos remain in root/raw/category/method/compression/videos/name.
    protocol_path = args.protocol.resolve()
    if digest(protocol_path) != manifest['protocol_sha256']:
        raise ValueError('Dataset protocol hash changed')
    protocol = json.loads(protocol_path.read_text())
    expected = {v['video_id']: v for v in protocol['videos']}
    if set(expected) != {v['video_id'] for v in manifest['videos']}:
        raise ValueError('Prepared video IDs differ from the complete locked inventory')
    for video in manifest['videos']:
        if any(video[k] != expected[video['video_id']][k] for k in
               ['split', 'group_id', 'source_ids', 'compression', 'manipulation_type', 'label']):
            raise ValueError('Prepared video metadata differs from locked inventory')
    prior = set(protocol['previously_observed_source_ids'])
    if any(set(v['source_ids']) & prior for v in manifest['videos'] if v['split'] == 'test'):
        raise ValueError('Final test contains previously observed sources')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.hub.set_dir(str(Path(__file__).resolve().parent.parent / 'data/cache/torch/hub'))
    device = choose_device(args.device)
    config = {**{k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'manifest': str(manifest_path), 'output': str(output), 'device': str(device),
              'manifest_sha256': digest(manifest_path), 'protocol_sha256': manifest['protocol_sha256'],
              'initialization': 'Resume transferred cloud full-data run' if args.initialize_from else 'ImageNet ResNet18',
              'transfer_note': 'MPS/device and batch size can change numerical results; this is an explicitly recorded continuation, not a bitwise reproduction.',
              'parent_checkpoint_sha256': digest(args.initialize_from) if args.initialize_from else None,
              'augmentation': 'Train only: horizontal flip, mild color jitter, JPEG quality55-95 with probability.5',
              'encoder_lr': 3e-5, 'head_lr': 3e-4, 'head_warmup_epochs': 1, 'weight_decay': 1e-4,
              'train_cap_per_video_per_epoch': 8, 'selection_val_cap_per_video': 8,
              'selection': 'Lowest validation balanced video BCE, patience3; test never used.',
              'source_sha256': {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}}
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Resumed configuration differs from original run')
    write_json(config_path, config)
    videos = {s: [v for v in manifest['videos'] if v['split'] == s] for s in ['train', 'val', 'test']}
    samples = {s: [v for v in manifest['samples'] if v['split'] == s] for s in ['train', 'val']}
    val_samples = [samples['val'][i] for i in capped_indices(samples['val'], 8)]
    val = Crops(manifest_path.parent, val_samples)
    model = SpatialModel(pretrained=True, fine_tune_last_block=True).to(device)
    optimizer = torch.optim.AdamW([{'params': model.encoder.layer4.parameters(), 'lr': 3e-5},
                                   {'params': model.classifier.parameters(), 'lr': 3e-4}], weight_decay=1e-4)
    history, best_loss, selected_epoch, bad_epochs, start_epoch = [], float('inf'), 0, 0, 1
    last_path, best_path = output / 'last.pt', output / 'best.pt'
    if not last_path.exists() and args.initialize_from:
        if not args.parent_best or not args.parent_best.is_file():
            raise ValueError('Transfer both last.pt and best.pt to preserve checkpoint selection')
        parent = torch.load(args.initialize_from, map_location='cpu', weights_only=True)
        parent_best = torch.load(args.parent_best, map_location='cpu', weights_only=True)
        parent_config = parent['config']
        if parent_config['manifest_sha256'] != config['manifest_sha256'] or parent_config['protocol_sha256'] != config['protocol_sha256']:
            raise ValueError('Transferred checkpoint uses different data or protocol')
        for key in ['epochs', 'patience', 'seed', 'encoder_lr', 'head_lr', 'weight_decay', 'train_cap_per_video_per_epoch', 'selection_val_cap_per_video']:
            if parent_config[key] != config[key]:
                raise ValueError('Scientific setting differs from parent: ' + key)
        if parent_best['epoch'] != parent['selected_epoch'] or parent_best['config']['manifest_sha256'] != config['manifest_sha256']:
            raise ValueError('Parent best checkpoint does not match parent last checkpoint')
        original_config = parent_config
        parent['config'] = config
        parent_best['config'] = config
        torch.save(parent, last_path)
        torch.save(parent_best, best_path)
        write_json(output / 'transfer_provenance.json', {'parent_checkpoint_sha256': digest(args.initialize_from),
                   'parent_best_sha256': digest(args.parent_best), 'parent_epoch': parent['epoch'],
                   'parent_config': original_config, 'new_device': str(device), 'new_batch_size': args.batch_size,
                   'fresh_final_test_evaluation_enabled': args.evaluate_final_test})
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model_state_dict']); optimizer.load_state_dict(saved['optimizer_state_dict'])
        history, best_loss, selected_epoch, bad_epochs = saved['history'], saved['best_loss'], saved['selected_epoch'], saved['bad_epochs']
        random.setstate(saved['python_rng']); torch.set_rng_state(saved['torch_rng'])
        start_epoch = saved['epoch'] + 1
    initial_prefix = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items() if not k.startswith('layer4.')}
    initial_bn = {k: v.detach().cpu().clone() for k, v in model.encoder.named_buffers()}

    def checkpoint(epoch):
        return {'schema_version': 1, 'architecture': 'resnet18_layer4_imagenet_linear',
                'model_state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'config': config, 'epoch': epoch, 'pilot_training_only': False, 'decision_threshold': .5,
                'detector': {'model': 'face_detection_yunet_2026may.onnx', 'score_threshold': .85,
                             'interval_seconds': 1., 'max_detection_size': 640},
                'face_selection': manifest['face_selection']}

    if args.verify_transfer_only:
        if not args.initialize_from:
            raise ValueError('Transfer verification requires --initialize-from')
        parent = torch.load(args.initialize_from, map_location='cpu', weights_only=True)
        if not all(torch.equal(v.detach().cpu(), parent['model_state_dict'][k]) for k, v in model.state_dict().items()):
            raise ValueError('Transferred model tensors differ')
        result = {'passed': True, 'parent_epoch': parent['epoch'], 'next_epoch': start_epoch,
                  'parent_selected_epoch': selected_epoch, 'new_device': str(device),
                  'new_batch_size': args.batch_size, 'optimizer_restored': True,
                  'weights_identical_to_parent': True, 'training_steps_run': 0, 'test_scored': False}
        write_json(output / 'transfer_verification.json', result)
        print(json.dumps(result, indent=2), flush=True)
        return
    criterion = nn.BCEWithLogitsLoss(reduction='none')
    for epoch in range(start_epoch, args.epochs + 1):
        if bad_epochs >= args.patience:
            break
        started = time.time()
        subset = [samples['train'][i] for i in capped_indices(samples['train'], 8, args.seed + epoch)]
        weights = sample_loss_weights(subset, videos['train'])
        train = Crops(manifest_path.parent, subset, augment=True, weights=weights)
        factor = .5 * (1 + math.cos(math.pi * (epoch - 1) / args.epochs))
        optimizer.param_groups[0]['lr'] = 0. if epoch == 1 else 3e-5 * factor
        optimizer.param_groups[1]['lr'] = (1e-3 if epoch == 1 else 3e-4 * factor)
        model.train()
        total, count = 0., 0
        for step, (images, labels, batch_weights) in enumerate(DataLoader(train, batch_size=args.batch_size, shuffle=False, num_workers=0)):
            optimizer.zero_grad()
            logits = model(images.to(device))
            loss = (criterion(logits, labels.float().to(device)) * batch_weights.float().to(device)).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if any(p.grad is None for p in model.parameters() if p.requires_grad) or not torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad]).all():
                raise RuntimeError('Missing/nonfinite gradient')
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.)
            optimizer.step()
            total += float(loss.detach()) * len(labels); count += len(labels)
            if step % 100 == 0:
                write_json(output / 'status.json', {'state': 'training', 'epoch': epoch, 'step': step,
                           'samples_seen': count, 'samples_this_epoch': len(train), 'elapsed_epoch_seconds': time.time() - started})
                print('Epoch', epoch, 'step', step, 'samples', count, '/', len(train), flush=True)
        write_json(output / 'status.json', {'state': 'validating', 'epoch': epoch, 'training_samples': count})
        rows, unavailable = evaluate(model, val, videos['val'], device, args.batch_size)
        val_loss = balanced_video_bce(rows)
        metrics = summarize(rows, .5)
        history.append({'epoch': epoch, 'training_weighted_bce': total / count, 'validation_balanced_video_bce': val_loss,
                        'validation_metrics': metrics, 'validation_unavailable': unavailable, 'elapsed_seconds': time.time() - started})
        if val_loss < best_loss - 1e-6:
            best_loss, selected_epoch, bad_epochs = val_loss, epoch, 0
            torch.save(checkpoint(epoch), output / 'best.tmp.pt'); (output / 'best.tmp.pt').replace(best_path)
        else:
            bad_epochs += 1
        saved = {**checkpoint(epoch), 'optimizer_state_dict': optimizer.state_dict(), 'history': history,
                 'best_loss': best_loss, 'selected_epoch': selected_epoch, 'bad_epochs': bad_epochs,
                 'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state()}
        torch.save(saved, output / 'last.tmp.pt'); (output / 'last.tmp.pt').replace(last_path)
        write_json(output / 'history.json', history)
        print('Epoch', epoch, 'balanced validation BCE', val_loss, 'metrics', metrics['overall'], flush=True)
        if bad_epochs >= args.patience:
            break
    model, saved = load_checkpoint(best_path, device)
    prefix_unchanged = all(torch.equal(v, model.encoder.state_dict()[k].cpu()) for k, v in initial_prefix.items())
    bn_unchanged = all(torch.equal(v, dict(model.encoder.named_buffers())[k].cpu()) for k, v in initial_bn.items())
    if not prefix_unchanged or not bn_unchanged:
        raise RuntimeError('Frozen prefix or BatchNorm buffers changed')
    # Threshold selection now uses ALL validation frames with inference-equivalent pooling.
    validation_rows, validation_unavailable = evaluate(model, Crops(manifest_path.parent, samples['val']), videos['val'], device, args.batch_size)
    selection = select_threshold(validation_rows)
    selection.update({'checkpoint_sha256_before_threshold': digest(best_path), 'selected_epoch': selected_epoch,
                      'validation': summarize(validation_rows, selection['threshold']), 'validation_unavailable': validation_unavailable,
                      'manifest_sha256': config['manifest_sha256'], 'test_scored': False})
    saved['decision_threshold'] = selection['threshold']
    saved['threshold_selection'] = {'source': 'validation_only', 'rule': selection['rule'], 'validation_manifest_sha256': config['manifest_sha256']}
    torch.save(saved, output / 'selected.pt')
    selection['selected_checkpoint_sha256'] = digest(output / 'selected.pt')
    write_json(output / 'selection_lock.json', selection)
    (output / 'selection_lock.sha256').write_text(digest(output / 'selection_lock.json') + '\n')
    if not args.evaluate_final_test:
        write_json(output / 'status.json', {'state': 'validation_complete', 'selected_epoch': selected_epoch,
                   'selected_checkpoint': str(output / 'selected.pt'), 'test_evaluated': False,
                   'reason': 'Local continuation defaults to validation-only; coordinate final evaluation with the cloud run.'})
        print('Validation complete; final test has not been evaluated.', flush=True)
        return
    # FIRST test loader is created strictly after model+threshold lock is on disk.
    test_samples = [s for s in manifest['samples'] if s['split'] == 'test']
    test_rows, test_unavailable = evaluate(model, Crops(manifest_path.parent, test_samples), videos['test'], device, args.batch_size)
    result = {'status': 'completed', 'selected_epoch': selected_epoch, 'threshold_selection': selection,
              'test': summarize(test_rows, selection['threshold']), 'test_at_predeclared_0_5': summarize(test_rows, .5),
              'test_videos': test_rows, 'test_unavailable': test_unavailable,
              'test_coverage': len(test_rows) / len(videos['test']),
              'test_errors': [r for r in test_rows if (r['score'] >= selection['threshold']) != bool(r['label'])],
              'frozen_prefix_unchanged': prefix_unchanged, 'batchnorm_buffers_unchanged': bn_unchanged,
              'limitations': ['Core FF++ only; performance on unseen generators and internet videos remains unknown.',
                             'Scores are uncalibrated. Source separation does not prove identity separation.',
                             'No usable faces means inconclusive; abstentions are reported separately.',
                             'No claim of almost zero mistakes. This final set must not be used for tuning.']}
    write_json(output / 'report.json', result)
    write_json(output / 'status.json', {'state': 'complete', 'selected_epoch': selected_epoch, 'test': result['test']})
    print('Complete', json.dumps(result['test'], indent=2), flush=True)


if __name__ == '__main__':
    main()
