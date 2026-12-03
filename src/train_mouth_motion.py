"""Fit a named head on frozen speech-pretrained mouth embeddings, without test use."""
import argparse
import json
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from .full_ffpp import digest, write_json
from .motion_learning import balanced_bce, loss_weights
from .train_full_spatial import summarize
from .train_motion import pool, threshold_at_fpr


def arrays(records, split):
    owners, x = [], []
    for record in records:
        if record['video']['split'] == split:
            for window in record['windows']:
                owners.append(record['video']); x.append(window['features'])
    return owners, np.asarray(x)


def fit(x, owners, c):
    weights = loss_weights(owners)
    scaler = StandardScaler().fit(x, sample_weight=weights)
    classifier = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(x),
        [r['label'] for r in owners], sample_weight=weights)
    if classifier.n_iter_[0] >= 2000:
        raise ValueError('Mouth classifier failed to converge')
    return {'scaler': scaler, 'classifier': classifier}


def predict(bundle, x):
    return bundle['classifier'].predict_proba(bundle['scaler'].transform(x))[:, 1]


def select_c(x, owners):
    groups = [r['group_id'] for r in owners]
    train_ids, hold_ids = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=2026).split(x, groups=groups))
    trials = {}
    for c in (.001, .01, .1):
        print('Speech-pretrained mouth inner training comparison C=', c, flush=True)
        model = fit(x[train_ids], [owners[i] for i in train_ids], c)
        rows = pool([owners[i] for i in hold_ids], predict(model, x[hold_ids]))
        trials[str(c)] = balanced_bce(rows)
    return min(trials, key=trials.get), trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if json.loads((args.features/'status.json').read_text())['state'] != 'complete':
        raise ValueError('Wait for complete mouth extraction')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'report.json').exists():
        raise FileExistsError('Mouth experiment already complete')
    records = [json.loads(p.read_text()) for p in sorted(args.features.glob('*.json'))
               if re.fullmatch(r'[0-9a-f]{64}\.json', p.name)]
    config = json.loads((args.features/'config.json').read_text())
    if any(r['provenance'] != config or r['video']['split'] not in ('train', 'val', 'external_val') for r in records):
        raise ValueError('Mouth source provenance or split changed')
    owners, x = arrays(records, 'train'); val_owners, vx = arrays(records, 'val')
    ext_owners, ex = arrays(records, 'external_val')
    groups = [r['group_id'] for r in owners]
    chosen, trials = select_c(x, owners)
    oof = np.zeros(len(x)); fold_choices = []
    for fold, (fit_ids, hold_ids) in enumerate(GroupKFold(n_splits=3).split(x, groups=groups), 1):
        print('Speech-pretrained mouth OOF fold', fold, flush=True)
        fold_owners = [owners[i] for i in fit_ids]
        fold_c, _ = select_c(x[fit_ids], fold_owners)
        fold_choices.append(float(fold_c))
        fold_model = fit(x[fit_ids], fold_owners, float(fold_c))
        oof[hold_ids] = predict(fold_model, x[hold_ids])
    model = fit(x, owners, float(chosen)); scores = predict(model, vx)
    rows = pool(val_owners, scores); threshold = threshold_at_fpr(rows, .1)
    window_rows = [{**owner, 'score': float(value)} for owner, value in zip(val_owners, scores, strict=True)]
    weights = args.output/'classifier.joblib'; joblib.dump(model, weights)
    write_json(args.output/'model.json', {'format': 'speech_pretrained_mouth_v1', 'provenance': config,
        'threshold': threshold, 'window_threshold': threshold_at_fpr(window_rows, .1),
        'upstream_sources_sha256': {str(path): digest(path) for path in Path('third_party/lipreading/lipreading').rglob('*.py')},
        'weights_sha256': digest(weights), 'trainer_sha256': digest(__file__)})
    report = {'split': 'val', 'metrics': summarize(rows, threshold), 'validation_scores': rows,
        'feature_directory': str(args.features.resolve()),
        'inner_selection_losses': trials, 'selected_c': float(chosen), 'oof_fold_choices': fold_choices,
        'oof_training_scores': pool(owners, oof),
        'training_videos': len({r['video_id'] for r in owners}), 'validation_videos': len(rows),
        'test_evaluated': False, 'limitations': ['Speech-pretrained representations can still contain appearance information.',
            'Landmark alignment differs from upstream; no claim of reproducing LipForensics.']}
    if len(ex):
        external = pool(ext_owners, predict(model, ex))
        report['external_genuine'] = {'covered': len(external),
            'false_positive_rate': sum(r['score'] >= threshold for r in external)/len(external),
            'scores': external}
    baseline = json.loads(Path('runs/motion_v2/report.json').read_text())['classifiers']['lips']
    old = {r['video_id']: r for r in baseline['validation_scores']}
    common = [r for r in rows if r['video_id'] in old]; old_rows = [old[r['video_id']] for r in common]
    report['matched_coverage_comparison'] = {'count': len(common),
        'candidate': summarize(common, threshold_at_fpr(common, .1)),
        'baseline': summarize(old_rows, threshold_at_fpr(old_rows, .1))}
    write_json(args.output/'report.json', report)
    print('COMPLETE speech-pretrained mouth comparison', report['metrics']['overall'], flush=True)


if __name__ == '__main__':
    main()
