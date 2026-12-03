"""Combine named motion heads with a separately OOF-trained speech mouth head."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .full_ffpp import digest, write_json
from .motion_learning import fit, predict
from .train_full_spatial import summarize
from .train_motion import threshold_at_fpr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--mouth', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output/'report.json').exists():
        raise FileExistsError('Hybrid comparison already complete')
    base = json.loads((args.base/'report.json').read_text())
    mouth = json.loads((args.mouth/'report.json').read_text())
    state = joblib.load(args.base/'training_state.joblib')
    keys = list(state['heads'])+['mouth_speech']
    train = {**state['train_scores'], 'mouth_speech': {r['video_id']: r['score'] for r in mouth['oof_training_scores']}}
    val = {**state['val_scores'], 'mouth_speech': {r['video_id']: r['score'] for r in mouth['validation_scores']}}
    train_ids = sorted(set.intersection(*(set(train[key]) for key in keys)))
    val_ids = sorted(set.intersection(*(set(val[key]) for key in keys)))
    videos = {r['video_id']: r for r in mouth['oof_training_scores']+mouth['validation_scores']}
    matrix = lambda scores, ids: np.array([[scores[key][identifier] for key in keys] for identifier in ids])
    model = fit('logistic', matrix(train, train_ids), None, [videos[i] for i in train_ids], 'aggregate')
    rows = [{**videos[i], 'score': float(score)} for i, score in zip(val_ids, predict(model, matrix(val, val_ids)), strict=True)]
    cutoff = threshold_at_fpr(rows, .2175); model.update(keys=keys, threshold=cutoff)
    weights = args.output/'aggregate.joblib'; joblib.dump(model, weights)
    write_json(args.output/'model.json', {'format': 'motion_upgrade_hybrid_v1', 'mode': 'dense',
        'base_model': str((args.base/'model.json').resolve()), 'base_model_sha256': digest(args.base/'model.json'),
        'mouth_model': str((args.mouth/'model.json').resolve()), 'mouth_model_sha256': digest(args.mouth/'model.json'),
        'weights_sha256': digest(weights), 'trainer_sha256': digest(__file__)})
    report = {'split': 'val', 'aggregate': summarize(rows, cutoff),
        'aggregate_at_10pct_fpr': summarize(rows, threshold_at_fpr(rows, .1)),
        'validation_scores': rows, 'coverage': {'train': len(train_ids), 'val': len(val_ids)},
        'classifiers': {**base['classifiers'], 'mouth_speech': {'name': 'Learned mouth movement',
            'metrics': mouth['metrics'], 'validation_scores': mouth['validation_scores']}},
        'test_evaluated': False, 'selection': 'Aggregate fit on nested source-group OOF predictions; validation thresholds only.',
        'limitations': ['Named scores use video-level labels, not physiological ground truth.',
            'Requires usable high-rate mouth windows; scores abstain when these are unavailable.']}
    external = {**state['external_scores'], 'mouth_speech': {r['video_id']: r['score'] for r in mouth.get('external_genuine', {}).get('scores', [])}}
    ext_ids = sorted(set.intersection(*(set(external[key]) for key in keys)))
    if ext_ids:
        scores = predict(model, matrix(external, ext_ids))
        report['external_genuine'] = {'count': len(scores), 'false_positive_rate': float(np.mean(scores >= cutoff)),
            'scores': [{'video_id': key, 'score': float(value)} for key, value in zip(ext_ids, scores, strict=True)]}
    write_json(args.output/'report.json', report)
    print('COMPLETE hybrid motion comparison', report['aggregate']['overall'], flush=True)


if __name__ == '__main__':
    main()
