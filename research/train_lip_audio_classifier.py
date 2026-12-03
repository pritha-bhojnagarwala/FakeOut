"""Compare fixed nonlinear heads using the existing speech feature cache."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .full_ffpp import digest, write_json
from .lip_audio_classifier import feature_map, probabilities
from .train_lip_audio import arrays, pooled, threshold, metrics


def balanced_loss(rows):
    losses = []
    for label in (0, 1):
        values = np.array([r['score'] for r in rows if r['target'] == label])
        values = np.clip(values, 1e-7, 1-1e-7)
        losses.append(float(-np.log(values if label else 1-values).mean()))
    return sum(losses)/2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.features/'config.json').read_text())
    if digest(Path(__file__).with_name('lip_audio.py')) != config['extractor_sha256']:
        raise ValueError('Raw feature extractor changed')
    args.output.mkdir(parents=True)
    records = [json.loads(p.read_text()) for p in sorted((args.features/'records').glob('*.json'))]
    if any(r['provenance'] != config for r in records):
        raise ValueError('Feature record provenance mismatch')
    train_rows, train_x, train_y, weights = arrays(records, 'train')
    val_rows, val_x, _, _ = arrays(records, 'dev')
    train_mapped = feature_map(train_x)
    trials, best_loss, best = {}, float('inf'), None
    candidates = [
        ('engineered_logistic', LogisticRegression(C=.1, max_iter=1000)),
        ('boosted_7_leaves', HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7,
            min_samples_leaf=100, l2_regularization=10., learning_rate=.1,
            early_stopping=False, random_state=2026)),
        ('boosted_15_leaves', HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15,
            min_samples_leaf=100, l2_regularization=10., learning_rate=.1,
            early_stopping=False, random_state=2026)),
    ]
    for name, classifier in candidates:
        print('Training timing head', name, flush=True)
        scaler = StandardScaler().fit(train_mapped, sample_weight=weights) if name == 'engineered_logistic' else None
        classifier.fit(scaler.transform(train_mapped) if scaler is not None else train_mapped,
                       train_y, sample_weight=weights)
        bundle = {'scaler': scaler, 'classifier': classifier}
        window_scores = probabilities(bundle, val_x)
        rows = pooled(val_rows, window_scores)
        cutoff = threshold(rows)
        result = metrics(rows, cutoff)
        loss = balanced_loss(rows)
        trials[name] = {'balanced_bce': loss, 'metrics': result}
        print(name, result, 'balanced BCE', loss, flush=True)
        if loss < best_loss:
            best_loss = loss
            best = (name, bundle, window_scores, rows, cutoff)
    name, bundle, scores, rows, cutoff = best
    weights_path = args.output/'classifier.joblib'
    joblib.dump(bundle, weights_path)
    window_rows = [{**r, 'target': int(r['offset_seconds'] != 0), 'score': float(value)}
                   for r, value in zip(val_rows, scores, strict=True)]
    write_json(args.output/'model.json', {
        **config, 'head_sha256': digest(Path(__file__).with_name('lip_audio_classifier.py')),
        'weights_sha256': digest(weights_path), 'selected_head': name,
        'threshold': cutoff, 'window_threshold': threshold(window_rows),
        'target': 'Controlled audio/visual timing mismatch',
    })
    write_json(args.output/'report.json', {
        'split': 'dev', 'selected_head': name, 'selection': 'Lowest balanced development video BCE',
        'trials': trials, 'metrics': metrics(rows, cutoff), 'scores': rows,
        'training_clips': len({r['file'] for r in train_rows}),
        'validation_clips': len({r['file'] for r in val_rows}),
        'limitations': ['Controlled audio offsets provide timing labels, not general deepfake labels.',
                       'Features measure mouth opening and audio energy, without phoneme recognition.'],
    })


if __name__ == '__main__':
    main()
