"""Compare DCT and FFT statistics on identical half-second face crops."""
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
from .train_frequency_context import INTERVAL
from .train_full_spatial import sample_loss_weights, summarize
from .video_utils import clip_face_box, create_yunet_detector, detect_faces_yunet, iter_sampled_frames

SIDE = 224
axis = np.fft.fftshift(np.fft.fftfreq(SIDE))
fx, fy = np.meshgrid(axis, axis)
radius = np.hypot(fx, fy)
angle = np.mod(np.arctan2(fy, fx), np.pi)
bins = [((radius >= low) & (radius < high) &
         (angle >= direction*np.pi/8) & (angle < (direction+1)*np.pi/8))
        for low, high in zip((.02, .06, .12, .22, .35), (.06, .12, .22, .35, .71))
        for direction in range(8)]
window = np.outer(np.hanning(SIDE), np.hanning(SIDE)).astype(np.float32)
detector = None


def spectrum(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gray-gray.mean()) * window, norm='ortho'))))


def features(crop):
    magnitude = spectrum(crop)
    fft = np.array([(magnitude[mask].mean(), magnitude[mask].std()) for mask in bins]).ravel()
    return np.concatenate((dct_features(crop), fft))


def extract(video):
    global detector
    if detector is None:
        cv2.setNumThreads(1)
        detector = create_yunet_detector(score_threshold=.85)
    rows = []
    for _, _, frame in iter_sampled_frames(video['video_path'], INTERVAL, video.get('fps_override'), video.get('start_offset', 0)):
        boxes = [clip_face_box(frame, face['bbox_xywh'])
                 for face in detect_faces_yunet(frame, detector, 640)]
        box = max((box for box in boxes if box is not None), key=lambda b: b[2]*b[3], default=None)
        if box is not None:
            x, y, w, h = box
            rows.append(features(cv2.resize(frame[y:y+h, x:x+w], (SIDE, SIDE))))
    return np.mean(rows, axis=0) if len(rows) >= 3 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    spatial = Path('runs/spatial_full_local_fresh_v1')
    config = json.loads((spatial/'config.json').read_text())
    lock_path = spatial/'selection_lock.json'
    lock = json.loads(lock_path.read_text())
    manifest_path = Path(config['manifest'])
    if (digest(lock_path) != (spatial/'selection_lock.sha256').read_text().strip()
            or digest(manifest_path) != lock['manifest_sha256']
            or digest(Path(config['protocol'])) != config['protocol_sha256']):
        raise ValueError('Locked data or selection record changed')
    manifest = json.loads(manifest_path.read_text())
    args.output.mkdir(parents=True)
    splits = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in ('train', 'val'):
            videos = [v for v in manifest['videos'] if v['split'] == split]
            covered, vectors = [], []
            for i, (video, vector) in enumerate(zip(videos, pool.map(extract, videos, chunksize=3), strict=True), 1):
                if vector is not None:
                    covered.append(video)
                    vectors.append(vector)
                if i % 100 == 0:
                    print(split, i, '/', len(videos), flush=True)
            splits[split] = covered, np.stack(vectors)
            np.savez_compressed(args.output/f'{split}_features.npz',
                                video_ids=[v['video_id'] for v in covered], features=splits[split][1])
    train, train_x = splits['train']
    val, val_x = splits['val']
    if sum(v['label'] == 0 for v in val) != 400:
        raise ValueError('Authentic validation coverage differs from baseline')
    budget = lock['validation']['overall']['confusion_matrix_true_rows_predicted_columns_0_1'][0][1]
    weights = sample_loss_weights(train, train).numpy()
    results = {}
    for name, columns in [('dct', slice(126)), ('fft', slice(126, None)), ('dct_fft', slice(None))]:
        scaler = StandardScaler().fit(train_x[:, columns])
        model = LogisticRegression(max_iter=1000).fit(scaler.transform(train_x[:, columns]),
                                                      [v['label'] for v in train], sample_weight=weights)
        scores = model.predict_proba(scaler.transform(val_x[:, columns]))[:, 1]
        rows = [{**{k: v[k] for k in ('video_id', 'group_id', 'label', 'manipulation_type', 'compression')},
                 'score': float(score)} for v, score in zip(val, scores, strict=True)]
        negatives = sorted((r['score'] for r in rows if r['label'] == 0), reverse=True)
        threshold = math.nextafter(negatives[budget], math.inf)
        metrics = summarize(rows, threshold)
        results[name] = {'metrics': metrics, 'validation_scores': rows,
                         'model': {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
                                   'coefficients': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0])}}
        print(name, metrics['overall'], flush=True)
    write_json(args.output/'report.json', {'split': 'val', 'interval_seconds': INTERVAL,
               'manifest_sha256': lock['manifest_sha256'], 'training_videos': len(train),
               'validation_videos': len(val), 'false_positive_budget': budget, 'results': results})


if __name__ == '__main__':
    main()
