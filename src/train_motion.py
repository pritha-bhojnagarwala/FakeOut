"""Extract motion data, train named classifiers, and evaluate on validation only."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .full_ffpp import digest, read_protocol, write_json
from .motion import INTERVAL, LANDMARKER, NAMES, extract_video
from .train_full_spatial import sample_loss_weights, summarize


def extract_job(job):
    video, destination, provenance = job
    path = Path(destination) / (video['video_id'].replace(':', '_')+'.json')
    if path.exists():
        record = json.loads(path.read_text())
        if record['provenance'] != provenance or record['video'] != video:
            raise ValueError('Existing motion record provenance changed')
        return str(path)
    if digest(video['video_path']) != video['video_sha256']:
        raise ValueError('Source video checksum changed')
    result = extract_video(video['video_path'])
    write_json(path, {'provenance': provenance, 'video': video, **result})
    return str(path)


def fit_classifier(x, owners):
    weights = sample_loss_weights(owners, owners).numpy()
    scaler = StandardScaler().fit(x, sample_weight=weights)
    classifier = LogisticRegression(max_iter=1000, C=.1).fit(scaler.transform(x),
                                                            [v['label'] for v in owners], sample_weight=weights)
    if classifier.n_iter_[0] >= 1000:
        raise ValueError('Motion classifier failed to converge')
    return {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
            'coefficients': classifier.coef_[0].tolist(), 'intercept': float(classifier.intercept_[0])}


def score(x, model):
    return expit(((x-model['mean'])/model['scale'])@model['coefficients']+model['intercept'])


def pool(owners, scores):
    grouped = defaultdict(list)
    videos = {}
    for owner, value in zip(owners, scores, strict=True):
        key = owner['video_id']
        videos[key] = owner
        grouped[key].append(float(value))
    return [{**videos[key], 'score': float(np.mean(values))} for key, values in grouped.items()]


def threshold_at_fpr(rows, rate):
    negatives = sorted((row['score'] for row in rows if row['label'] == 0), reverse=True)
    if not negatives:
        raise ValueError('No authentic validation examples')
    budget = math.floor(rate*len(negatives))
    return math.nextafter(negatives[min(budget, len(negatives)-1)], math.inf)


def collect(records, split, key):
    owners, features = [], []
    for record in records:
        if record['video']['split'] != split:
            continue
        for window in record['windows']:
            if key in window['features']:
                owners.append(record['video'])
                features.append(window['features'][key])
    return owners, np.array(features)


def train(records, output, provenance):
    model = {**provenance, 'classifiers': {}, 'unavailable': {}}
    report = {'split': 'val', 'classifiers': {}, 'coverage': {}}
    train_scores, val_scores = {}, {}
    for key, name in NAMES.items():
        train_owners, train_x = collect(records, 'train', key)
        val_owners, val_x = collect(records, 'val', key)
        methods = {v['manipulation_type'] for v in train_owners}
        val_methods = {v['manipulation_type'] for v in val_owners}
        if len(methods) < 5 or len(val_methods) < 5:
            model['unavailable'][key] = ('Training and validation lack audio-supported examples from all categories'
                                         if key == 'lip_audio' else 'Insufficient usable training or validation evidence')
            print(name, model['unavailable'][key], flush=True)
            continue
        print('Training', name, len(train_x), 'windows', flush=True)
        fitted = fit_classifier(train_x, train_owners)
        val_window_scores = score(val_x, fitted)
        rows = pool(val_owners, val_window_scores)
        fitted['threshold'] = threshold_at_fpr(rows, .1)
        window_rows = [{**owner, 'score': float(s)} for owner, s in zip(val_owners, val_window_scores, strict=True)]
        fitted['window_threshold'] = threshold_at_fpr(window_rows, .1)
        model['classifiers'][key] = fitted
        report['classifiers'][key] = {'name': name, 'training_videos': len({v['video_id'] for v in train_owners}),
            'validation_videos': len(rows), 'metrics': summarize(rows, fitted['threshold']),
            'validation_scores': rows}
        # Predictions from group-disjoint training folds form the aggregate's training inputs.
        groups = [v['group_id'] for v in train_owners]
        oof = np.zeros(len(train_owners))
        for fit_indices, hold_indices in GroupKFold(n_splits=3).split(train_x, groups=groups):
            fold = fit_classifier(train_x[fit_indices], [train_owners[i] for i in fit_indices])
            oof[hold_indices] = score(train_x[hold_indices], fold)
        train_scores[key] = {r['video_id']: r['score'] for r in pool(train_owners, oof)}
        val_scores[key] = {r['video_id']: r['score'] for r in rows}
    if not train_scores:
        raise ValueError('No motion classifiers could be trained')
    # Audio can be absent in uploaded clips. It remains a separate optional classifier.
    keys = [key for key in train_scores if key != 'lip_audio']
    train_ids = sorted(set.intersection(*(set(train_scores[key]) for key in keys)))
    val_ids = sorted(set.intersection(*(set(val_scores[key]) for key in keys)))
    videos = {r['video']['video_id']: r['video'] for r in records}
    train_x = np.array([[train_scores[key][identifier] for key in keys] for identifier in train_ids])
    val_x = np.array([[val_scores[key][identifier] for key in keys] for identifier in val_ids])
    aggregate = fit_classifier(train_x, [videos[i] for i in train_ids])
    aggregate['keys'] = keys
    rows = [{**videos[i], 'score': float(s)} for i, s in zip(val_ids, score(val_x, aggregate), strict=True)]
    aggregate['threshold'] = threshold_at_fpr(rows, .2175)
    model['aggregate'] = aggregate
    report['aggregate'] = summarize(rows, aggregate['threshold'])
    report['validation_scores'] = rows
    report['coverage'] = {'train': len(train_ids), 'val': len(val_ids)}
    report['unavailable'] = model['unavailable']
    report['limitations'] = [
        'Classifiers use real/fake video labels, without verified labels for unnatural blinks, gaze or occlusions.',
        'Visibility features are proxies for occlusion and tracking quality.',
        'Iris measurements do not reconstruct the true three-dimensional fixation point.',
        'Monocular alignment compensates in-plane pose. Residual out-of-plane pose can affect shape measurements.',
        'Audio-envelope correlation is a synchronization proxy and does not recognize phonemes.',
        'Scores and flagged windows require external validation before causal or physiological claims.',
    ]
    write_json(output/'model.json', model)
    write_json(output/'report.json', report)
    print('Motion validation results', report['aggregate']['overall'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use one to eight workers')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output/'records'
    destination.mkdir(exist_ok=True)
    if (output/'report.json').exists():
        raise FileExistsError('Training report already exists')
    manifest_path = Path('data/spatial/full_local_v1/manifest.json')
    protocol_root = Path('data/ffpp_full_v1')
    protocol = read_protocol(protocol_root)
    manifest = json.loads(manifest_path.read_text())
    if manifest['protocol_sha256'] != digest(protocol_root/'protocol.json'):
        raise ValueError('Manifest protocol mismatch')
    expected = {v['video_id']: v for v in protocol['videos']}
    videos = [v for v in manifest['videos'] if v['split'] in ('train', 'val')]
    if Counter(v['split'] for v in videos) != {'train': 6000, 'val': 2000}:
        raise ValueError('Expected complete training and validation splits')
    for video in videos:
        if any(video[k] != expected[video['video_id']][k]
               for k in ('split', 'label', 'group_id', 'source_ids')):
            raise ValueError('Split or label changed')
    provenance = {'extractor_sha256': digest(Path(__file__).with_name('motion.py')),
                  'landmarker_sha256': digest(LANDMARKER), 'manifest_sha256': digest(manifest_path),
                  'interval_seconds': INTERVAL, 'trainer_sha256': digest(__file__),
                  'tracker_sha256': digest(Path(__file__).with_name('face_tracking.py')),
                  'measurements_sha256': digest(Path(__file__).with_name('motion_measurements.py'))}
    config_path = output/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != provenance:
        raise ValueError('Cannot resume with changed extraction or training code')
    write_json(config_path, provenance)
    started = time.monotonic()
    failures, paths = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_job, (v, str(destination), provenance)): v for v in videos}
        for future in as_completed(futures):
            try:
                paths.append(future.result())
            except Exception as error:
                failures.append({'video_id': futures[future]['video_id'], 'error': str(error)})
            if (len(paths)+len(failures)) % 25 == 0:
                state = {'state': 'extracting', 'completed': len(paths), 'expected': len(videos),
                         'failures': failures, 'elapsed_seconds': time.monotonic()-started}
                write_json(output/'status.json', state)
                print('Motion extraction', len(paths), '/', len(videos), 'failures', len(failures),
                      'elapsed', round(state['elapsed_seconds']), 'seconds', flush=True)
    if failures:
        write_json(output/'status.json', {'state': 'failed', 'failures': failures})
        raise RuntimeError('Extraction failed. Inspect status before resuming.')
    records = [json.loads(Path(path).read_text()) for path in sorted(paths)]
    write_json(output/'status.json', {'state': 'training', 'completed': len(paths)})
    train(records, output, provenance)
    write_json(output/'status.json', {'state': 'complete', 'completed': len(paths), 'test_evaluated': False})


if __name__ == '__main__':
    main()
