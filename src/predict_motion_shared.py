"""Versioned motion/audio inference with shared extraction and recheck caching."""
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.special import expit

from .full_ffpp import digest
from .lip_audio import alignment_features
from .lip_audio_classifier import probabilities
from .motion import LANDMARKER, NAMES
from .motion_shared import extract_shared

ROOT = Path(__file__).resolve().parents[1]


def cached_extract(video, mode, cache_dir=None, mouth_features=False):
    """Model-independent measurements, invalidated by every extractor dependency."""
    import hashlib
    sources = {name: digest(Path(__file__).with_name(name)) for name in
        ('motion_shared.py', 'motion.py', 'motion_measurements.py', 'face_tracking.py', 'video_utils.py', 'lip_audio.py')}
    sources['inference_extraction'] = digest(__file__)
    mouth_key = None
    if mouth_features:
        from .mouth_speech import WEIGHTS
        mouth_key = {'encoder': digest(WEIGHTS), 'source': digest(Path(__file__).with_name('mouth_speech.py')),
            'upstream': {str(path.relative_to(ROOT)): digest(path) for path in (ROOT/'third_party/lipreading/lipreading').rglob('*.py')}}
    key = hashlib.sha256(json.dumps({'video': digest(video), 'mode': mode,
        'sources': sources, 'landmarker': digest(LANDMARKER), 'mouth': mouth_key}, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir) if cache_dir is not None else ROOT/'runs/app_motion_cache'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/(key+'.json')
    if path.exists():
        try:
            content = json.loads(path.read_text())
            payload = content['data']
            encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
            if content['key'] == key and hashlib.sha256(encoded).hexdigest() == content['checksum']:
                return payload, True
        except (ValueError, KeyError, TypeError):
            pass
    result = extract_shared(video, mode=mode, include_mouth=mouth_features)
    if mouth_features:
        import torch
        from .mouth_speech import encode, load_encoder
        candidates = [i for i, window in enumerate(result['windows'])
            if result['mouths'][i].shape == (29, 96, 96)
            and (window['samples']-1)/(window['end_seconds']-window['start_seconds']) >= 23]
        chosen = [candidates[i] for i in np.unique(np.linspace(0, len(candidates)-1, min(3, len(candidates))).astype(int))] if candidates else []
        result['mouth_embeddings'] = []
        if chosen:
            device = 'mps' if torch.backends.mps.is_available() else 'cpu'
            model = load_encoder('cpu')
            # Embedding extraction returns before the upstream word classifier.
            # Keep that unused temporal classifier off the GPU.
            model.tcn = torch.nn.Identity()
            model = model.to(device)
            embeddings = encode(model, [result['mouths'][i] for i in chosen], device)
            result['mouth_embeddings'] = [{**{k: result['windows'][i][k] for k in ('start_seconds', 'end_seconds')},
                'features': values.tolist()} for i, values in zip(chosen, embeddings, strict=True)]
    result.pop('mouths', None)
    encoded = json.dumps(result, sort_keys=True, allow_nan=False).encode()
    if len(encoded) <= 32*1024**2:
        temporary = path.with_suffix(f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps({'key': key, 'checksum': hashlib.sha256(encoded).hexdigest(), 'data': result}, allow_nan=False))
        temporary.replace(path)
        files = sorted(directory.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        total = 0
        for entry in files:
            total += entry.stat().st_size
            if total > 256*1024**2 and entry != path:
                entry.unlink()
    return result, False


def logistic(values, fitted):
    return expit(((np.asarray(values)-fitted['mean'])/fitted['scale'])@fitted['coefficients']+fitted['intercept'])


def motion_result(data, model_path):
    model_path = Path(model_path)
    model = json.loads(model_path.read_text())
    if model.get('format') == 'motion_upgrade_hybrid_v1':
        from .motion_learning import predict
        from .mouth_motion_predict import mouth_result
        if digest(model['base_model']) != model['base_model_sha256'] or digest(model['mouth_model']) != model['mouth_model_sha256']:
            raise ValueError('Hybrid component changed')
        weights = model_path.parent/'aggregate.joblib'
        if digest(weights) != model['weights_sha256']:
            raise ValueError('Hybrid aggregate changed')
        result = motion_result(data, model['base_model'])
        result['classifiers'].append(mouth_result(data, model['mouth_model']))
        aggregate = joblib.load(weights)
        available = {r['key']: r['score'] for r in result['classifiers'] if r['status'] == 'complete'}
        score = float(predict(aggregate, np.array([[available[key] for key in aggregate['keys']]]))[0]) if all(key in available for key in aggregate['keys']) else None
        result.update(score=score, status='complete' if score is not None else 'insufficient_evidence',
                      decision_threshold=aggregate['threshold'], model_sha256=digest(model_path))
        return result
    upgraded = model.get('format') == 'motion_upgrade_v1'
    if upgraded:
        from .motion_learning import predict
        landmark_hash = model.get('landmarker_sha256', model['extraction_provenance'].get('landmarker_sha256'))
        if landmark_hash != digest(LANDMARKER):
            raise ValueError('Motion landmarker differs from training')
        for name, checksum in model['runtime_sha256'].items():
            if digest(Path(__file__).with_name(name)) != checksum:
                raise ValueError('Motion runtime differs from trained model: '+name)
        weights = model_path.parent/'classifiers.joblib'
        if digest(weights) != model['weights_sha256']:
            raise ValueError('Motion weights changed')
        bundle = joblib.load(weights)
        heads, aggregate = bundle['heads'], bundle['aggregate']
    else:
        if model['extractor_sha256'] != digest(Path(__file__).with_name('motion.py')) or model['landmarker_sha256'] != digest(LANDMARKER):
            raise ValueError('Motion extractor differs from training')
        heads, aggregate = model['classifiers'], model.get('aggregate')
    results, available = [], {}
    for key, name in NAMES.items():
        if key == 'lip_audio':
            continue
        fitted = heads.get(key)
        windows = [w for w in data['windows'] if key in w['features']]
        if fitted is None or not windows:
            results.append({'key': key, 'name': name, 'status': 'unavailable', 'score': None,
                            'reason': 'Insufficient clear tracked samples'})
            continue
        values = np.array([w['features'][key] for w in windows])
        sequences = np.array([w['sequence'] for w in windows], dtype='float32') if upgraded and fitted['kind'] == 'sequence_tcn' else None
        scores = predict(fitted, values, sequences) if upgraded else logistic(values, fitted)
        value = float(scores.mean()); available[key] = value
        results.append({'key': key, 'name': name, 'status': 'complete', 'score': value,
            'flagged': value >= fitted['threshold'], 'decision_threshold': fitted['threshold'],
            'intervals': [{'start_seconds': w['start_seconds'], 'end_seconds': w['end_seconds'], 'score': float(s)}
                for w, s in zip(windows, scores, strict=True) if s >= fitted['window_threshold']]})
    value = None
    if aggregate and all(key in available for key in aggregate['keys']):
        values = np.array([[available[key] for key in aggregate['keys']]])
        value = float(predict(aggregate, values)[0]) if upgraded else float(logistic(values, aggregate)[0])
    return {'status': 'complete' if value is not None else 'insufficient_evidence', 'score': value,
        'decision_threshold': aggregate['threshold'] if aggregate else None, 'classifiers': results,
        'sampling_interval_seconds': data['sampling_interval_seconds'], 'model_sha256': digest(model_path),
        'interpretation': 'Named measurements associated with video labels; flags do not establish a physical cause.'}


def audio_result(signals, model_path):
    model_path = Path(model_path); model = json.loads(model_path.read_text())
    for key, name in [('extractor_sha256', 'lip_audio.py'), ('head_sha256', 'lip_audio_classifier.py')]:
        if model[key] != digest(Path(__file__).with_name(name)):
            raise ValueError('Audio predictor differs from training')
    weights = model_path.parent/'classifier.joblib'
    if model['landmarker_sha256'] != digest(LANDMARKER) or model['weights_sha256'] != digest(weights):
        raise ValueError('Audio landmark model or weights changed')
    windows, features = [], []
    for window in signals['windows']:
        values = alignment_features(window['mouth'], window['audio']['0.0'])
        if values is not None:
            windows.append(window); features.append(values)
    base = {'key': 'lip_audio', 'name': NAMES['lip_audio']}
    if not features:
        return {**base, 'status': 'unavailable', 'score': None,
                'reason': signals['reason'] or 'Insufficient audible speech'}
    scores = probabilities(joblib.load(weights), features); score = float(scores.mean())
    return {**base, 'status': 'complete', 'score': score,
        'flagged': score >= model['threshold'], 'decision_threshold': model['threshold'],
        'model_sha256': digest(model_path), 'score_type': 'uncalibrated timing-mismatch score',
        'intervals': [{'start_seconds': window['start_seconds'], 'end_seconds': window['end_seconds'], 'score': float(value)}
            for window, value in zip(windows, scores, strict=True) if value >= model['window_threshold']]}


def predict_motion_and_audio(video, motion_model, audio_model=None, cache_dir=None):
    started = time.monotonic()
    metadata = json.loads(Path(motion_model).read_text()) if motion_model else {}
    mode = metadata.get('mode', 'legacy')
    with_mouth = metadata.get('format') == 'motion_upgrade_hybrid_v1'
    if with_mouth:
        from .mouth_motion_predict import check_model
        check_model(metadata['mouth_model'])
    data, hit = cached_extract(video, mode, cache_dir, mouth_features=with_mouth)
    result = motion_result(data, motion_model) if motion_model else {'status': 'unavailable', 'score': None, 'classifiers': []}
    if audio_model is not None:
        # The original audio model was trained at 10 Hz without smoothing. It
        # cannot receive the new 25 Hz/smoothed inputs without retraining.
        speech = data['speech']
        if mode != 'legacy' and data['audio_reason'] is None:
            old_data, _ = cached_extract(video, 'legacy', cache_dir)
            speech = old_data['speech']
        result['classifiers'].append(audio_result(speech, audio_model))
    result['processing'] = {'cache_hit': hit, 'mode': mode,
        'elapsed_seconds': time.monotonic()-started, 'extraction_timings_seconds': data['timings_seconds']}
    return result
