"""Named inference for the frozen speech-pretrained mouth comparison."""
import json
from pathlib import Path

import joblib
import numpy as np

from .full_ffpp import digest
from .mouth_speech import ROOT, WEIGHTS
from .train_mouth_motion import predict


def check_model(model_path):
    model_path = Path(model_path); model = json.loads(model_path.read_text())
    config = model['provenance']
    if config['weights_sha256'] != digest(WEIGHTS) or config['encoder_source_sha256'] != digest(Path(__file__).with_name('mouth_speech.py')):
        raise ValueError('Speech encoder differs from trained features')
    for name, checksum in model.get('upstream_sources_sha256', {}).items():
        if digest(ROOT/name) != checksum:
            raise ValueError('Upstream speech code changed')
    if model['weights_sha256'] != digest(model_path.parent/'classifier.joblib'):
        raise ValueError('Mouth classifier changed')
    return model


def mouth_result(data, model_path):
    model = check_model(model_path)
    windows = data.get('mouth_embeddings', [])
    base = {'key': 'mouth_speech', 'name': 'Learned mouth movement'}
    if not windows:
        return {**base, 'status': 'unavailable', 'score': None, 'reason': 'Insufficient clear high-rate mouth samples'}
    values = np.array([w['features'] for w in windows])
    bundle = joblib.load(Path(model_path).parent/'classifier.joblib')
    scores = predict(bundle, values); score = float(scores.mean())
    return {**base, 'status': 'complete', 'score': score, 'flagged': score >= model['threshold'],
        'decision_threshold': model['threshold'], 'model_sha256': digest(model_path),
        'intervals': [{'start_seconds': w['start_seconds'], 'end_seconds': w['end_seconds'], 'score': float(s)}
            for w, s in zip(windows, scores, strict=True) if s >= model['window_threshold']]}
