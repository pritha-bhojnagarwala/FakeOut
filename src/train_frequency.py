"""Fit a compact video classifier on block-DCT statistics from YuNet crops."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .full_ffpp import digest, write_json
from .spatial_data import validate_manifest
from .train_full_spatial import capped_indices, sample_loss_weights, summarize


def dct_features(image):
    """Mean and variation of log AC magnitudes across 8x8 luminance blocks."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    height, width = gray.shape
    blocks = gray.reshape(height // 8, 8, width // 8, 8).transpose(0, 2, 1, 3)
    blocks = blocks.reshape(-1, 8, 8)
    horizontal = cv2.dct(blocks.reshape(-1, 8), flags=cv2.DCT_ROWS).reshape(-1, 8, 8)
    vertical = np.ascontiguousarray(horizontal.transpose(0, 2, 1)).reshape(-1, 8)
    coefficients = cv2.dct(vertical, flags=cv2.DCT_ROWS).reshape(-1, 64)[:, 1:]
    magnitude = np.log1p(np.abs(coefficients))
    return np.concatenate([magnitude.mean(axis=0), magnitude.std(axis=0)])


def video_features(root, videos, samples, split):
    grouped = defaultdict(list)
    for index, sample in enumerate(samples, 1):
        path = (root / sample['crop_path']).resolve()
        if not path.is_relative_to(root) or digest(path) != sample['crop_sha256']:
            raise ValueError(f'Invalid crop or checksum: {path}')
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.shape != (224, 224, 3):
            raise ValueError(f'Invalid crop dimensions: {path}')
        grouped[sample['video_id']].append(dct_features(image))
        if index % 10000 == 0:
            print(split, index, '/', len(samples), 'crops', flush=True)
    covered = [v for v in videos if len(grouped[v['video_id']]) >= 3]
    return covered, np.stack([np.mean(grouped[v['video_id']], axis=0) for v in covered])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spatial-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.spatial_run / 'config.json').read_text())
    lock_path = args.spatial_run / 'selection_lock.json'
    lock = json.loads(lock_path.read_text())
    manifest_path = Path(config['manifest']).resolve()
    if (digest(lock_path) != (args.spatial_run / 'selection_lock.sha256').read_text().strip()
            or digest(manifest_path) != lock['manifest_sha256']
            or digest(Path(config['protocol'])) != config['protocol_sha256']):
        raise ValueError('The locked dataset or selection record changed')
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest, require_holdout=True)
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1)
    splits = {}
    for split in ('train', 'val'):
        videos = [v for v in manifest['videos'] if v['split'] == split]
        samples = [s for s in manifest['samples'] if s['split'] == split]
        if split == 'train':
            samples = [samples[i] for i in capped_indices(samples, 8)]
        splits[split] = video_features(manifest_path.parent, videos, samples, split)
    train, train_x = splits['train']
    val, val_x = splits['val']
    scaler = StandardScaler().fit(train_x)
    model = LogisticRegression(max_iter=1000).fit(
        scaler.transform(train_x), [v['label'] for v in train],
        sample_weight=sample_loss_weights(train, train).numpy(),
    )
    scores = model.predict_proba(scaler.transform(val_x))[:, 1]
    rows = [{**{k: v[k] for k in ('video_id', 'group_id', 'label', 'manipulation_type', 'compression')},
             'score': float(score)} for v, score in zip(val, scores, strict=True)]
    negatives = sorted((r['score'] for r in rows if r['label'] == 0), reverse=True)
    budget = lock['validation']['overall']['confusion_matrix_true_rows_predicted_columns_0_1'][0][1]
    if len(negatives) != 400:
        raise ValueError('Validation coverage differs from the spatial baseline')
    threshold = math.nextafter(negatives[budget], math.inf)
    metrics = summarize(rows, threshold)
    write_json(args.output / 'model.json', {
        'features': '8x8 luminance DCT log AC magnitude means and standard deviations, averaged across crops',
        'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
        'coefficients': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]),
        'threshold': threshold, 'manifest_sha256': lock['manifest_sha256'],
    })
    write_json(args.output / 'report.json', {
        'split': 'val', 'training_videos': len(train), 'validation_videos': len(val),
        'features': train_x.shape[1], 'false_positive_budget': budget,
        'metrics': metrics, 'validation_scores': rows,
    })
    print(json.dumps(metrics['overall'], indent=2), flush=True)


if __name__ == '__main__':
    main()
