import numpy as np
from src.motion import blink_events, geometry_residual, correlation, window_features


def test_blink_count_ignores_open_eyes_and_truncated_closures():
    times = np.arange(30)*.1
    assert blink_events(np.ones(30), times)[0] == 0
    eyes = np.ones(30)
    eyes[8:10] = .1
    eyes[:2] = .1
    eyes[-2:] = .1
    events = blink_events(eyes, times)
    np.testing.assert_allclose(events, [1/2.9, .2, .2])


def test_pose_residual_removes_global_translation_rotation_and_scale():
    shape = np.random.default_rng(7).normal(size=(15, 2))
    theta = .3
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    changed = shape@rotation*1.5+3
    assert geometry_residual(shape, changed) < 1e-10
    changed[3] += 1
    assert geometry_residual(shape, changed) > .01


def test_correlations_are_finite_for_constant_or_missing_variation():
    assert correlation(np.ones(30), np.zeros(30)) == 0
    assert correlation([1], [2]) == 0


def test_boundary_measurement_cancels_uniform_camera_translation():
    from src.motion import CONTOUR, boundary_flow
    rng = np.random.default_rng(23)
    before = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    import cv2
    after = cv2.warpAffine(before, np.array([[1, 0, 2], [0, 1, 0]], dtype=np.float32), (320, 240))
    points = np.zeros((478, 3))
    angles = np.linspace(0, 2*np.pi, len(CONTOUR), endpoint=False)
    points[CONTOUR, :2] = np.c_[160+50*np.cos(angles), 120+65*np.sin(angles)]
    points[33, :2], points[263, :2] = [140, 105], [180, 105]
    result = boundary_flow(before, after, points)
    assert result is not None and result[0] < .01


def test_audio_measurements_require_usable_sound_and_preserve_zero_lag_peak():
    from src.motion import GEOMETRY, window_features
    from src.motion_measurements import measure
    rng = np.random.default_rng(3)
    points = rng.normal(size=(478, 3))
    base = measure(points)
    rows = []
    times = np.arange(30)*.1
    movement = np.sin(times*5)**2*.2+.05
    for t, mouth in zip(times, movement, strict=True):
        measures = dict(base, mouth_openness=float(mouth))
        rows.append({'time': t, 'measurements': measures,
                     'geometry': points[GEOMETRY, :2].tolist(), 'pose': [0., 0., 0.],
                     'boundary': [0., 0.], 'visibility': [0., 1., 10., 3., 100.]})
    assert 'lip_audio' not in window_features(rows, None)
    assert 'lip_audio' not in window_features(rows, (times, np.zeros(30)))
    features = window_features(rows, (times, movement))
    assert np.argmax(features['lip_audio'][:11]) == 5
    assert all(np.isfinite(value).all() for value in features.values())
