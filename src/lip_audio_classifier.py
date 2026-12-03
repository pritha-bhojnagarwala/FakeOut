"""Inference for learned audio/visual timing heads on cached landmark/audio features."""
import json
from pathlib import Path

import joblib
import numpy as np

from .full_ffpp import digest
from .lip_audio import alignment_features, extract_signals
from .motion import LANDMARKER, NAMES


def feature_map(values):
    values = np.asarray(values, dtype=float)
    correlations = values[:, :11]
    peak = correlations.max(axis=1)
    middle = correlations[:, 5]
    return np.column_stack((values, peak, peak-middle,
        np.abs(correlations.argmax(axis=1)-5)/5,
        middle-correlations[:, [0, 1, 9, 10]].mean(axis=1),
        np.abs(correlations[:, :5]-correlations[:, 6:][:, ::-1]).mean(axis=1)))


def probabilities(bundle, values):
    mapped = feature_map(values)
    if bundle['scaler'] is not None:
        mapped = bundle['scaler'].transform(mapped)
    return bundle['classifier'].predict_proba(mapped)[:, 1]


def predict_lip_audio(video, model_path):
    model_path = Path(model_path)
    model = json.loads(model_path.read_text())
    if model['extractor_sha256'] != digest(Path(__file__).with_name('lip_audio.py')):
        raise ValueError('Audio/visual extractor differs from training')
    if model['head_sha256'] != digest(__file__) or model['landmarker_sha256'] != digest(LANDMARKER):
        raise ValueError('Audio/visual predictor or landmarks differ from training')
    weights = model_path.parent / 'classifier.joblib'
    if digest(weights) != model['weights_sha256']:
        raise ValueError('Synchronization classifier weights changed')
    bundle = joblib.load(weights)
    signals = extract_signals(video)
    windows, features = [], []
    for window in signals['windows']:
        values = alignment_features(window['mouth'], window['audio']['0.0'])
        if values is not None:
            windows.append(window)
            features.append(values)
    base = {'key': 'lip_audio', 'name': NAMES['lip_audio']}
    if not features:
        return {**base, 'status': 'unavailable', 'score': None,
                'reason': signals['reason'] or 'Insufficient audible speech'}
    scores = probabilities(bundle, features)
    score = float(scores.mean())
    return {**base, 'status': 'complete', 'score': score,
        'flagged': score >= model['threshold'], 'decision_threshold': model['threshold'],
        'model_sha256': digest(model_path), 'score_type': 'uncalibrated timing-mismatch score',
        'intervals': [{'start_seconds': window['start_seconds'], 'end_seconds': window['end_seconds'],
                       'score': float(value)} for window, value in zip(windows, scores, strict=True)
                      if value >= model['window_threshold']]}
