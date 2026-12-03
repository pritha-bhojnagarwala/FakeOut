"""Compare named logistic, tree and temporal heads with training-only selection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .full_ffpp import digest, write_json
from .motion import LANDMARKER, NAMES
from .motion_learning import SEQUENCE_COLUMNS, balanced_bce, fit, predict
from .train_full_spatial import summarize
from .train_motion import pool, threshold_at_fpr


def collect(records, key, split):
    owners, values, sequences = [], [], []
    for record in records:
        if record['video']['split'] != split:
            continue
        eligible = [(i, w) for i, w in enumerate(record['windows']) if key in w['features']]
        arrays = None
        if eligible and record.get('arrays_path'):
            arrays = np.load(record['arrays_path'], allow_pickle=False)['sequences']
        for i, window in eligible:
            owners.append(record['video']); values.append(window['features'][key])
            if arrays is not None:
                sequences.append(arrays[i])
    return owners, np.array(values), np.array(sequences) if sequences else None


def sliced(values, indices):
    return values[indices] if values is not None else None


def log(*values):
    print(*values, flush=True)


def select_family(candidates, x, seq, owners, key, context):
    groups = np.array([r['group_id'] for r in owners])
    fit_ids, select_ids = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=2026).split(x, groups=groups))
    assert not set(groups[fit_ids]) & set(groups[select_ids])
    trials = {}
    for candidate in candidates:
        log('Motion head', key, context, candidate, 'windows', len(fit_ids))
        fitted = fit(candidate, x[fit_ids], sliced(seq, fit_ids), [owners[i] for i in fit_ids], key)
        rows = pool([owners[i] for i in select_ids], predict(fitted, x[select_ids], sliced(seq, select_ids)))
        loss = balanced_bce(rows)
        trials[candidate] = {'balanced_video_bce': loss}
        log('Inner result', key, context, candidate, loss)
    return min(trials, key=lambda candidate: trials[candidate]['balanced_video_bce']), trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'report.json').exists():
        raise FileExistsError('Completed model selection already exists')
    paths = sorted((args.features/'records').glob('*.json'))
    records = [json.loads(path.read_text()) for path in paths]
    if not records or any(r['video']['split'] not in ('train', 'val', 'external_val') for r in records):
        raise ValueError('Only training/development records are permitted')
    dense = 'arrays_path' in records[0]
    provenance = records[0]['provenance']
    if any(r['provenance'] != provenance for r in records):
        raise ValueError('Mixed extraction provenance')
    if dense:
        state = json.loads((args.features/'status.json').read_text())
        if state['state'] != 'extraction_complete' or state['completed'] != state['expected']:
            raise ValueError('Dense extraction has not completed')
        for record in records:
            if digest(record['arrays_path']) != record['arrays_sha256']:
                raise ValueError('Feature arrays changed')
    model_path = args.output/'classifiers.joblib'
    checkpoint_path = args.output/'training_state.joblib'
    if checkpoint_path.exists():
        state = joblib.load(checkpoint_path)
        if state['provenance'] != provenance:
            raise ValueError('Resume provenance changed')
        heads, report, train_scores, val_scores, external_scores = (state[k] for k in
            ('heads', 'report', 'train_scores', 'val_scores', 'external_scores'))
    else:
        heads = {}; train_scores = {}; val_scores = {}; external_scores = {}
        report = {'split': 'val', 'classifiers': {}, 'selection':
            'Nested source-group selection: candidate chosen by balanced video BCE on a 20% inner training holdout, repeated independently inside each outer OOF fold; validation never selects families.',
            'test_evaluated': False, 'feature_directory': str(args.features.resolve())}
    for key, name in NAMES.items():
        if key == 'lip_audio' or key in heads:
            continue
        owners, x, seq = collect(records, key, 'train')
        val_owners, vx, vs = collect(records, key, 'val')
        ext_owners, ex, es = collect(records, key, 'external_val')
        if not len(x) or not len(vx):
            report['classifiers'][key] = {'status': 'unavailable'}
            continue
        groups = np.array([r['group_id'] for r in owners])
        candidates = ['logistic', 'boosted_7', 'boosted_15']
        if seq is not None and key in SEQUENCE_COLUMNS:
            candidates.append('sequence_tcn')
        chosen, trials = select_family(candidates, x, seq, owners, key, 'full training selection')
        log('Selected', key, chosen, 'using training holdout only')
        oof = np.zeros(len(x), dtype=float)
        fold_choices = []
        for fold_index, (fit_ids, hold_ids) in enumerate(GroupKFold(n_splits=3).split(x, groups=groups)):
            log('Motion head', key, 'OOF fold', fold_index+1)
            fold_owners = [owners[i] for i in fit_ids]
            fold_choice, _ = select_family(candidates, x[fit_ids], sliced(seq, fit_ids), fold_owners, key, f'outer fold {fold_index+1}')
            fold_choices.append(fold_choice)
            fitted = fit(fold_choice, x[fit_ids], sliced(seq, fit_ids), fold_owners, key)
            oof[hold_ids] = predict(fitted, x[hold_ids], sliced(seq, hold_ids))
        fitted = fit(chosen, x, seq, owners, key)
        window_scores = predict(fitted, vx, vs)
        rows = pool(val_owners, window_scores)
        cutoff = threshold_at_fpr(rows, .1)
        windows = [{**owner, 'score': float(score)} for owner, score in zip(val_owners, window_scores, strict=True)]
        fitted.update(threshold=cutoff, window_threshold=threshold_at_fpr(windows, .1))
        heads[key] = fitted
        train_scores[key] = {r['video_id']: r['score'] for r in pool(owners, oof)}
        val_scores[key] = {r['video_id']: r['score'] for r in rows}
        ext_rows = pool(ext_owners, predict(fitted, ex, es)) if len(ex) else []
        external_scores[key] = {r['video_id']: r['score'] for r in ext_rows}
        report['classifiers'][key] = {'name': name, 'selected': chosen, 'inner_trials': trials, 'oof_fold_choices': fold_choices,
            'training_videos': len({r['video_id'] for r in owners}), 'validation_videos': len(rows),
            'metrics': summarize(rows, cutoff), 'validation_scores': rows,
            'external_genuine': {'covered': len(ext_rows),
                'false_positive_rate': sum(r['score'] >= cutoff for r in ext_rows)/len(ext_rows) if ext_rows else None}}
        log('Validation', key, report['classifiers'][key]['metrics']['overall'], 'external', report['classifiers'][key]['external_genuine'])
        temporary = checkpoint_path.with_suffix('.joblib.tmp')
        joblib.dump({'provenance': provenance, 'heads': heads, 'report': report,
            'train_scores': train_scores, 'val_scores': val_scores, 'external_scores': external_scores}, temporary)
        temporary.replace(checkpoint_path)
        write_json(args.output/'status.json', {'state': 'training', 'completed_heads': list(heads)})
    keys = list(heads)
    videos = {r['video']['video_id']: r['video'] for r in records}
    train_ids = sorted(set.intersection(*(set(train_scores[key]) for key in keys)))
    val_ids = sorted(set.intersection(*(set(val_scores[key]) for key in keys)))
    ext_ids = sorted(set.intersection(*(set(external_scores[key]) for key in keys)))
    matrix = lambda scores, ids: np.array([[scores[key][identifier] for key in keys] for identifier in ids])
    tx = matrix(train_scores, train_ids); vx = matrix(val_scores, val_ids)
    aggregate = fit('logistic', tx, None, [videos[i] for i in train_ids], 'aggregate')
    rows = [{**videos[i], 'score': float(score)} for i, score in zip(val_ids, predict(aggregate, vx), strict=True)]
    cutoff = threshold_at_fpr(rows, .2175)
    aggregate.update(keys=keys, threshold=cutoff)
    report.update(aggregate=summarize(rows, cutoff), aggregate_at_10pct_fpr=summarize(rows, threshold_at_fpr(rows, .1)),
        validation_scores=rows, coverage={'train': len(train_ids), 'val': len(val_ids), 'external_val': len(ext_ids)})
    if ext_ids:
        scores = predict(aggregate, matrix(external_scores, ext_ids))
        report['external_genuine'] = {'count': len(scores), 'false_positive_rate': float(np.mean(scores >= cutoff)),
            'scores': [{'video_id': key, 'score': float(value)} for key, value in zip(ext_ids, scores, strict=True)]}
    # A frozen baseline comparison on both complete and common-covered cohorts.
    baseline = json.loads(Path('runs/motion_v2/report.json').read_text())
    old = {r['video_id']: r for r in baseline['validation_scores']}
    common = [r for r in rows if r['video_id'] in old]
    baseline_common = [old[r['video_id']] for r in common]
    report['matched_coverage_comparison'] = {
        'count': len(common), 'candidate': summarize(common, threshold_at_fpr(common, .2175)),
        'baseline': summarize(baseline_common, threshold_at_fpr(baseline_common, .2175))}
    joblib.dump({'heads': heads, 'aggregate': aggregate}, model_path)
    write_json(args.output/'model.json', {'format': 'motion_upgrade_v1', 'mode': provenance.get('mode', 'legacy'),
        'extraction_provenance': provenance, 'weights_sha256': digest(model_path),
        'landmarker_sha256': digest(LANDMARKER),
        'runtime_sha256': {name: digest(Path(__file__).with_name(name)) for name in
                          ('motion_learning.py', 'motion_shared.py', 'motion.py', 'face_tracking.py', 'motion_measurements.py')},
        'trainer_sha256': digest(__file__), 'target': 'FF++ video labels, not physiological ground truth'})
    write_json(args.output/'report.json', report)
    write_json(args.output/'status.json', {'state': 'complete', 'test_evaluated': False})
    log('COMPLETE motion head comparison', args.output, report['aggregate']['overall'])


if __name__ == '__main__':
    main()
