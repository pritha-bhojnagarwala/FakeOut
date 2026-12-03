"""Compare face, full-frame, and face-plus-surround DCT features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .full_ffpp import digest, write_json
from .train_frequency import dct_features
from .train_full_spatial import sample_loss_weights, summarize
from .video_utils import clip_face_box, create_yunet_detector, detect_faces_yunet, iter_sampled_frames

INTERVAL = .5
VARIANTS = ('face', 'full_frame', 'face_and_surround')
detector = None


def square_features(image):
    return dct_features(cv2.resize(image, (224, 224)))


def extract(video):
    global detector
    if detector is None:
        cv2.setNumThreads(1)
        detector = create_yunet_detector(score_threshold=.85)
    features = []
    for _, _, frame in iter_sampled_frames(video['video_path'], INTERVAL):
        boxes = [clip_face_box(frame, d['bbox_xywh']) for d in detect_faces_yunet(frame, detector, 640)]
        box = max((b for b in boxes if b is not None), key=lambda b: b[2]*b[3], default=None)
        if box is None:
            continue
        x, y, w, h = box
        height, width = frame.shape[:2]
        left, right = max(0, x-w), min(width, x+2*w)
        top, bottom = max(0, y-h), min(height, y+2*h)
        regions = [frame[top:y, left:right], frame[y+h:bottom, left:right],
                   frame[y:y+h, left:x], frame[y:y+h, x+w:right]]
        context = [(region.shape[0]*region.shape[1], square_features(region))
                   for region in regions if min(region.shape[:2]) >= 8]
        if not context:
            continue
        face = square_features(frame[y:y+h, x:x+w])
        surround = np.average([f for _, f in context], axis=0, weights=[area for area, _ in context])
        features.append(np.concatenate([face, square_features(frame), surround]))
    return np.mean(features, axis=0) if len(features) >= 3 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    run = Path('runs/spatial_full_local_fresh_v1')
    config = json.loads((run/'config.json').read_text())
    lock_path = run/'selection_lock.json'
    lock = json.loads(lock_path.read_text())
    manifest_path = Path(config['manifest'])
    if (digest(lock_path) != (run/'selection_lock.sha256').read_text().strip()
            or digest(manifest_path) != lock['manifest_sha256']
            or digest(Path(config['protocol'])) != config['protocol_sha256']):
        raise ValueError('Locked dataset or selection record changed')
    manifest = json.loads(manifest_path.read_text())
    args.output.mkdir(parents=True)
    splits = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ('train', 'val'):
            videos = [v for v in manifest['videos'] if v['split'] == split]
            covered, features = [], []
            for i, (video, feature) in enumerate(zip(videos, pool.map(extract, videos, chunksize=3), strict=True), 1):
                if feature is not None:
                    covered.append(video)
                    features.append(feature)
                if i % 100 == 0:
                    print(split, i, '/', len(videos), flush=True)
            splits[split] = covered, np.stack(features)
            np.savez_compressed(args.output/f'{split}_features.npz',
                                video_ids=[v['video_id'] for v in covered], features=splits[split][1])
    train, train_features = splits['train']
    val, val_features = splits['val']
    negative_count = sum(v['label'] == 0 for v in val)
    budget = math.floor(.2175 * negative_count)
    results = {}
    weights = sample_loss_weights(train, train).numpy()
    for name, columns in zip(VARIANTS, (slice(126), slice(126, 252), np.r_[0:126, 252:378]), strict=True):
        train_x, val_x = train_features[:, columns], val_features[:, columns]
        scaler = StandardScaler().fit(train_x)
        model = LogisticRegression(max_iter=1000).fit(scaler.transform(train_x), [v['label'] for v in train],
                                                      sample_weight=weights)
        scores = model.predict_proba(scaler.transform(val_x))[:, 1]
        rows = [{**{k: v[k] for k in ('video_id', 'group_id', 'label', 'manipulation_type', 'compression')},
                 'score': float(score)} for v, score in zip(val, scores, strict=True)]
        negatives = sorted((r['score'] for r in rows if r['label'] == 0), reverse=True)
        threshold = math.nextafter(negatives[budget], math.inf)
        results[name] = {'metrics': summarize(rows, threshold), 'validation_scores': rows,
                         'model': {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                                   'coefficients': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0])}}
        print(name, results[name]['metrics']['overall'], flush=True)
    write_json(args.output/'report.json', {
        'split': 'val', 'interval_seconds': INTERVAL, 'manifest_sha256': lock['manifest_sha256'],
        'training_videos': len(train), 'validation_videos': len(val), 'false_positive_budget': budget,
        'results': results,
    })


if __name__ == '__main__':
    main()
