"""Dense motion measurements and individually named, learned video classifiers."""
from collections import defaultdict
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import cv2
import mediapipe as mp
import numpy as np
from scipy.special import expit

from .face_tracking import FaceTracker
from .full_ffpp import digest
from .motion_measurements import measure
from .video_utils import iter_sampled_frames

ROOT = Path(__file__).resolve().parents[1]
LANDMARKER = ROOT / 'models/face_landmarker.task'
INTERVAL = .1
WINDOW_SECONDS = 3.
MIN_SAMPLES = 20
NAMES = {
    'blinking': 'Eye-blink pattern',
    'lips': 'Lip movement',
    'gaze': 'Eye-gaze coordination',
    'head_face': 'Head–face movement consistency',
    'expression': 'Expression coordination',
    'shape': 'Face-shape stability',
    'smoothness': 'Motion smoothness',
    'boundary': 'Face-boundary motion',
    'occlusion': 'Visibility and occlusion consistency',
    'lip_audio': 'Lip–audio synchronization',
}
CONTOUR = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
           397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
           172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
GEOMETRY = [1, 4, 33, 133, 362, 263, 61, 291, 13, 14, 105, 334, 152, 234, 454]


def correlation(a, b):
    if len(a) < 3 or np.std(a) < 1e-7 or np.std(b) < 1e-7:
        return 0.
    return float(np.corrcoef(a, b)[0, 1])


def statistics(values):
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    return np.concatenate((array.mean(0), array.std(0), np.quantile(array, .1, axis=0),
                           np.quantile(array, .9, axis=0)))


def blink_events(openness, times):
    baseline = max(float(np.quantile(openness, .8)), .05)
    closed = np.asarray(openness) < baseline * .6
    durations = []
    start = None
    for i, flag in enumerate(closed):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            # Exclude events truncated by either boundary of the window.
            if start > 0:
                durations.append(times[i] - times[start])
            start = None
    duration = max(times[-1] - times[0], .1)
    return [len(durations) / duration,
            float(np.mean(durations)) if durations else 0.,
            float(np.max(durations)) if durations else 0.]


def normalize(points):
    center = (points[33, :2] + points[263, :2]) / 2
    direction = points[263, :2] - points[33, :2]
    scale = max(float(np.linalg.norm(direction)), 1e-6)
    cosine, sine = direction / scale
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return (points[:, :2] - center) @ rotation / scale


def geometry_residual(previous, current):
    """Remove best-fit global rotation, translation and scale in the image plane."""
    a, b = previous - previous.mean(0), current - current.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    rotation = u @ vt
    scale = float(np.sum((a @ rotation) * b) / max(np.sum(a*a), 1e-8))
    return float(np.sqrt(np.mean((a @ rotation * scale - b)**2)))


def boundary_flow(previous, current, points):
    # Only the face contour and its local surround contribute to these features.
    # A 32-pixel margin provides context for the flow pyramid and the boundary ring.
    low = np.floor(points[CONTOUR, :2].min(axis=0)).astype(int) - 32
    high = np.ceil(points[CONTOUR, :2].max(axis=0)).astype(int) + 33
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(high, [current.shape[1], current.shape[0]])
    if x1-x0 < 16 or y1-y0 < 16:
        return None
    previous = previous[y0:y1, x0:x1]
    current = current[y0:y1, x0:x1]
    points = points.copy()
    points[:, :2] -= [x0, y0]
    flow = cv2.calcOpticalFlowFarneback(previous, current, None, .5, 3, 15, 3, 5, 1.2, 0)
    mask = np.zeros(current.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points[CONTOUR, :2].astype('int32')), 1)
    kernel = np.ones((9, 9), np.uint8)
    outer = cv2.dilate(mask, kernel)
    inner = cv2.erode(mask, kernel)
    rim = (mask - inner).astype(bool)
    surround = (outer - mask).astype(bool)
    if rim.sum() < 20 or surround.sum() < 20:
        return None
    inside = flow[rim]
    outside = flow[surround]
    a, b = np.median(inside, axis=0), np.median(outside, axis=0)
    scale = max(float(np.linalg.norm(points[33, :2] - points[263, :2])), 1.)
    return [float(np.linalg.norm(a-b) / scale),
            float(np.std(np.linalg.norm(inside - b, axis=1)) / scale)]


def audio_envelope(video):
    """Decode available audio to a 10 ms RMS envelope, preserving stream offset."""
    if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:
        return None, 'Audio decoder unavailable'
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
                            '-show_entries', 'stream=start_time', '-of', 'json', str(video)],
                           capture_output=True, text=True, timeout=30, check=True)
    streams = json.loads(probe.stdout).get('streams', [])
    if not streams:
        return None, 'This video has no audio track'
    start = float(streams[0].get('start_time', 0))
    with tempfile.TemporaryDirectory(prefix='fakeout-audio-') as folder:
        output = Path(folder) / 'audio.wav'
        subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0:a:0',
                        '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(output)],
                       capture_output=True, timeout=120, check=True)
        with wave.open(str(output)) as wav:
            values = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(float) / 32768
    values = values[:len(values)//160*160]
    if not len(values):
        return None, 'Audio track contains no usable samples'
    rms = np.sqrt(np.mean(values.reshape(-1, 160)**2, axis=1))
    if float(np.max(rms)) < .001:
        return None, 'Audio track is silent'
    return (start + np.arange(len(rms))*.01, rms), None


def window_features(rows, audio):
    times = np.array([r['time'] for r in rows])
    values = np.array([[r['measurements'][key] for key in (
        'left_eye_openness', 'right_eye_openness', 'mouth_openness',
        'mouth_width_to_face', 'left_iris_position', 'right_iris_position',
        'brow_left_height', 'brow_right_height', 'nose_to_chin')] for r in rows])
    delta = np.diff(times)
    speed = np.diff(values, axis=0) / delta[:, None]
    acceleration = np.diff(speed, axis=0) / ((delta[1:]+delta[:-1])/2)[:, None]
    normalized = np.array([r['geometry'] for r in rows])
    geometric_speed = np.diff(normalized, axis=0) / delta[:, None, None]
    residuals = [geometry_residual(a, b) for a, b in zip(normalized[:-1], normalized[1:])]
    pose = np.array([r['pose'] for r in rows])
    pose_speed = np.diff(pose, axis=0) / delta[:, None]
    features = {
        'blinking': np.r_[statistics(values[:, :2]), statistics(speed[:, :2]),
                          blink_events(values[:, 0], times), blink_events(values[:, 1], times),
                          correlation(values[:, 0], values[:, 1])],
        'lips': np.r_[statistics(values[:, 2:4]), statistics(speed[:, 2:4]),
                      statistics(acceleration[:, 2:4])],
        'gaze': np.r_[statistics(values[:, 4:6]), statistics(speed[:, 4:6]),
                      statistics(values[:, 4]+values[:, 5]-1),
                      correlation(values[:, 4], values[:, 5]), statistics(pose)],
        'head_face': np.r_[statistics(residuals), statistics(pose_speed),
                           correlation(np.linalg.norm(pose_speed, axis=1),
                                       np.linalg.norm(geometric_speed, axis=(1, 2)))],
        'expression': np.r_[statistics(values[:, [0, 1, 2, 6, 7]]),
                            [correlation(values[:, a], values[:, b])
                             for a, b in [(0, 1), (0, 6), (1, 7), (2, 6), (2, 7)]]],
        'shape': np.r_[statistics(normalized.reshape(len(rows), -1)), statistics(residuals)],
        'smoothness': np.r_[statistics(np.linalg.norm(geometric_speed, axis=2)),
                            statistics(acceleration)],
    }
    flows = [r['boundary'] for r in rows if r['boundary'] is not None]
    if len(flows) >= MIN_SAMPLES//2:
        features['boundary'] = statistics(flows)
    # Visibility is a proxy for tracking and occlusion consistency, not an occluder label.
    visibility = np.array([r['visibility'] for r in rows])
    features['occlusion'] = np.r_[statistics(visibility), statistics(np.abs(np.diff(visibility, axis=0))),
                                  np.mean(delta > INTERVAL*1.5)]
    if audio is not None:
        audio_times, energy = audio
        if times[0] >= audio_times[0] and times[-1] <= audio_times[-1]:
            activity = np.interp(times, audio_times, energy)
            if activity.max() > .002 and activity.std() > .0005:
                mouth = values[:, 2]
                lags = [correlation(mouth[max(0, lag):len(mouth)+min(0, lag)],
                                    activity[max(0, -lag):len(activity)-max(0, lag)])
                        for lag in range(-5, 6)]
                features['lip_audio'] = np.r_[lags, statistics(activity), statistics(mouth)]
    return {key: value.tolist() for key, value in features.items() if np.isfinite(value).all()}


def extract_video(video, model=LANDMARKER):
    cv2.setNumThreads(1)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2,
        output_facial_transformation_matrixes=True)
    tracker = FaceTracker()
    tracks = defaultdict(list)
    previous_gray = None
    sampled = 0
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for index, time, frame in iter_sampled_frames(video, INTERVAL):
            sampled += 1
            h, w = frame.shape[:2]
            scale = min(1., 640/max(h, w))
            image = cv2.resize(frame, (round(w*scale), round(h*scale)))
            h, w = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detected = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(time*1000))
            points = [np.array([[p.x*w, p.y*h, p.z*w] for p in face]) for face in detected.face_landmarks]
            boxes = []
            for face in points:
                low, high = face[:, :2].min(0), face[:, :2].max(0)
                boxes.append((*low, *(high-low)))
            ids = tracker.update(boxes)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            for face, box, track, matrix in zip(points, boxes, ids,
                                                detected.facial_transformation_matrixes, strict=True):
                left_width = np.linalg.norm(face[33, :2]-face[133, :2])
                right_width = np.linalg.norm(face[362, :2]-face[263, :2])
                if min(left_width, right_width) < 6 or min(box[2:]) < 35:
                    continue
                normalized = normalize(face)
                rotation = np.asarray(matrix)[:3, :3]
                pose = cv2.Rodrigues(rotation)[0].flatten()
                out_of_frame = np.mean((face[:, 0]<0)|(face[:, 0]>=w)|(face[:, 1]<0)|(face[:, 1]>=h))
                patch = gray[max(0,int(box[1])):min(h,int(box[1]+box[3])),
                             max(0,int(box[0])):min(w,int(box[0]+box[2]))]
                if not patch.size:
                    continue
                flow = boundary_flow(previous_gray, gray, face) if previous_gray is not None else None
                tracks[track].append({'time': time, 'frame_index': index, 'measurements': measure(face),
                    'geometry': normalized[GEOMETRY].tolist(), 'pose': pose.tolist(), 'area': box[2]*box[3],
                    'boundary': flow, 'visibility': [out_of_frame, left_width/right_width,
                        float(cv2.Laplacian(patch, cv2.CV_32F).var()), float(patch.std()), float(patch.mean())]})
            previous_gray = gray
    audio, audio_reason = audio_envelope(video)
    windows = []
    if tracks:
        primary = max(tracks, key=lambda track: sum(r['area'] for r in tracks[track]))
        bins = defaultdict(list)
        for row in tracks[primary]:
            bins[int(row['time']//WINDOW_SECONDS)].append(row)
        for group in bins.values():
            if len(group) < MIN_SAMPLES or group[-1]['time']-group[0]['time'] < 1.8:
                continue
            if max(np.diff([r['time'] for r in group])) > .31:
                continue
            windows.append({'track_id': primary, 'start_seconds': group[0]['time'],
                'end_seconds': group[-1]['time'], 'samples': len(group),
                'features': window_features(group, audio)})
    return {'schema_version': 1, 'sampled_frames': sampled, 'usable_tracks': len(tracks),
            'windows': windows, 'audio_reason': audio_reason,
            'sampling_interval_seconds': INTERVAL}


def predict_motion(video, model_path):
    model_path = Path(model_path)
    model = json.loads(model_path.read_text())
    if model['extractor_sha256'] != digest(Path(__file__)) or model['landmarker_sha256'] != digest(LANDMARKER):
        raise ValueError('Motion feature extractor or landmarker differs from trained model')
    data = extract_video(video)
    results = []
    scores_for_branch = []
    for key, name in NAMES.items():
        fitted = model['classifiers'].get(key)
        usable = [w for w in data['windows'] if key in w['features']]
        if fitted is None or not usable:
            results.append({'name': name, 'key': key, 'status': 'unavailable', 'score': None,
                            'reason': model['unavailable'].get(key, 'Insufficient clear tracked samples')})
            continue
        x = np.array([w['features'][key] for w in usable])
        scores = expit(((x-fitted['mean'])/fitted['scale'])@fitted['coefficients']+fitted['intercept'])
        score = float(scores.mean())
        results.append({'name': name, 'key': key, 'status': 'complete', 'score': score,
            'flagged': score >= fitted['threshold'], 'decision_threshold': fitted['threshold'],
            'intervals': [{'start_seconds': w['start_seconds'], 'end_seconds': w['end_seconds'],
                           'score': float(s)} for w, s in zip(usable, scores, strict=True)
                          if s >= fitted['window_threshold']]})
        scores_for_branch.append((key, score))
    aggregate = model.get('aggregate')
    available = dict(scores_for_branch)
    overall = None
    if aggregate and all(key in available for key in aggregate['keys']):
        x = np.array([available[key] for key in aggregate['keys']])
        overall = float(expit(((x-aggregate['mean'])/aggregate['scale'])@aggregate['coefficients']+aggregate['intercept']))
    return {'status': 'complete' if overall is not None else 'insufficient_evidence', 'score': overall,
            'decision_threshold': aggregate['threshold'] if aggregate else None,
            'classifiers': results, 'sampling_interval_seconds': INTERVAL,
            'model_sha256': digest(model_path),
            'interpretation': 'Named flags identify classifiers of manipulation-associated measurements; they do not establish a physical cause.'}
