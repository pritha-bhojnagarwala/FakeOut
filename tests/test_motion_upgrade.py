"""Checks that protect motion timing, source weighting and inference caching."""
import json

import numpy as np
import pytest

from src.motion import GEOMETRY
from src.motion_learning import loss_weights, SequenceHead
from src.motion_shared import MEASURES, sequence, speech_windows


def test_sampling_keeps_event_order_and_normalizes_personal_eye_opening():
    rows = []
    for i in range(75):
        values = {key: .2 for key in MEASURES}
        values['left_eye_openness'] = .02 if 25 <= i <= 30 else .2
        rows.append({'time': i*.04, 'measurements': values, 'pose': [0., 0., 0.],
                     'geometry': np.zeros((len(GEOMETRY), 2)).tolist(), 'visibility': [0., 1., 50., 30., 100.]})
    result = sequence(rows)
    assert result.shape == (60, 47)
    assert result[:15, 0].min() == 1
    assert result[20:25, 0].min() < .2
    assert result[30:, 0].min() == 1


def test_training_mass_is_equal_per_video_and_balanced_across_real_domains():
    videos = [{'video_id': str(i), 'label': 1, 'manipulation_type': method}
              for i, method in enumerate(['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures'])]
    videos += [{'video_id': 'real', 'label': 0, 'manipulation_type': 'youtube'},
               {'video_id': 'external', 'label': 0, 'manipulation_type': 'youtube', 'domain': 'LAV-DF'}]
    owners = videos+videos[:1]*4
    weights = loss_weights(owners)
    masses = {v['video_id']: sum(w for r, w in zip(owners, weights, strict=True) if r['video_id'] == v['video_id'])/weights.sum() for v in videos}
    assert masses['real'] == pytest.approx(.25)
    assert masses['external'] == pytest.approx(.25)
    assert all(masses[str(i)] == pytest.approx(.125) for i in range(4))


def test_selection_loss_does_not_give_a_larger_genuine_domain_more_influence():
    from src.motion_learning import balanced_bce
    rows = [{'label': 0, 'score': .2}, {'label': 0, 'score': .8, 'domain': 'LAV-DF'}]
    rows += [{'label': 1, 'score': .8, 'manipulation_type': method}
             for method in ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']]
    loss = balanced_bce(rows)
    assert balanced_bce(rows+[rows[1]]*100) == pytest.approx(loss)


def test_audio_windows_do_not_pad_or_bridge_tracking_gaps():
    times = np.arange(0, 6, .1)
    rows = [{'time': float(t), 'measurements': {'mouth_openness': .1+.05*np.sin(t*5)}} for t in times]
    audio = (times, .01+.005*np.sin(times*5))
    result = speech_windows(rows, audio, None)
    assert result['windows']
    for window in result['windows']:
        assert window['times'][0] >= .8
        assert window['times'][-1] <= times[-1]-.8
        assert len(window['mouth']) == len(window['audio']['0.8'])
    damaged = [r for r in rows if not 1.2 < r['time'] < 2.0]
    assert len(speech_windows(damaged, audio, None)['windows']) < len(result['windows'])


def test_temporal_head_can_distinguish_ordered_measurements():
    import torch
    torch.manual_seed(2026)
    model = SequenceHead(2).eval()
    values = torch.rand(2, 60, 2)
    values[1] = values[0].flip(0)
    with torch.inference_mode():
        scores = model(values)
    assert scores.shape == (2,)
    assert not torch.allclose(scores[0], scores[1], atol=1e-8)


def test_recheck_cache_invalidates_changed_video_and_repairs_corruption(tmp_path, monkeypatch):
    from src import predict_motion_shared as runtime
    video = tmp_path/'video.mp4'; video.write_bytes(b'first')
    calls = []
    def extract(*args, **kwargs):
        calls.append(1)
        return {'windows': [], 'mouths': [], 'speech': {'windows': [], 'reason': 'none'}}
    monkeypatch.setattr(runtime, 'extract_shared', extract)
    _, hit = runtime.cached_extract(video, 'legacy', tmp_path/'cache'); assert not hit
    _, hit = runtime.cached_extract(video, 'legacy', tmp_path/'cache'); assert hit
    assert len(calls) == 1
    path = next((tmp_path/'cache').glob('*.json'))
    data = json.loads(path.read_text()); data['data']['windows'] = [123]; path.write_text(json.dumps(data))
    _, hit = runtime.cached_extract(video, 'legacy', tmp_path/'cache'); assert not hit
    video.write_bytes(b'second')
    _, hit = runtime.cached_extract(video, 'legacy', tmp_path/'cache'); assert not hit
    assert len(calls) == 3


def test_low_fps_mouth_window_abstains_without_loading_speech_encoder(tmp_path, monkeypatch):
    from src import predict_motion_shared as runtime
    from src import mouth_speech
    video = tmp_path/'video.mp4'; video.write_bytes(b'low-fps fixture')
    monkeypatch.setattr(runtime, 'extract_shared', lambda *args, **kwargs: {
        'windows': [{'start_seconds': 0., 'end_seconds': 2.96, 'samples': 45}],
        'mouths': [np.zeros((29, 96, 96), dtype='uint8')]})
    def forbidden(*args, **kwargs):
        raise AssertionError('Low-rate input must not run the speech model')
    monkeypatch.setattr(mouth_speech, 'load_encoder', forbidden)
    data, hit = runtime.cached_extract(video, 'dense', tmp_path/'cache', mouth_features=True)
    assert not hit
    assert data['mouth_embeddings'] == []


def test_silent_dense_video_does_not_trigger_an_extra_audio_landmark_pass(tmp_path, monkeypatch):
    from src import predict_motion_shared as runtime
    model = tmp_path/'model.json'; model.write_text(json.dumps({'mode': 'dense'}))
    calls = []
    def extract(video, mode, *args, **kwargs):
        calls.append(mode)
        assert mode == 'dense'
        return {'speech': {'windows': [], 'reason': 'This video has no audio track'},
                'audio_reason': 'This video has no audio track', 'timings_seconds': {}}, False
    monkeypatch.setattr(runtime, 'cached_extract', extract)
    monkeypatch.setattr(runtime, 'motion_result', lambda *args: {'classifiers': []})
    monkeypatch.setattr(runtime, 'audio_result', lambda *args: {'key': 'lip_audio', 'status': 'unavailable'})
    result = runtime.predict_motion_and_audio('unused.mp4', model, 'audio.json')
    assert calls == ['dense']
    assert result['classifiers'][0]['status'] == 'unavailable'
