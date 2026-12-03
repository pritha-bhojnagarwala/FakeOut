"""Shared, profiled landmark extraction; the legacy mode preserves trained inputs.

The 25 Hz single-face mode is experimental and must use its own fitted models.
It never feeds changed measurements to the existing 10 Hz classifiers.
"""
from collections import defaultdict
import time

import cv2
import mediapipe as mp
import numpy as np

from .face_tracking import FaceTracker
from .lip_audio import OFFSETS
from .motion import (GEOMETRY, LANDMARKER, MIN_SAMPLES, WINDOW_SECONDS,
                     audio_envelope, boundary_flow, normalize, window_features)
from .motion_measurements import measure
from .video_utils import iter_sampled_frames

MEASURES = ('left_eye_openness', 'right_eye_openness', 'mouth_openness',
            'mouth_width_to_face', 'left_iris_position', 'right_iris_position',
            'brow_left_height', 'brow_right_height', 'nose_to_chin')


def speech_windows(rows, audio, reason, minimum=20):
    if audio is None:
        return {'windows': [], 'reason': reason}
    audio_times, energy = audio
    grouped = defaultdict(list)
    for row in rows:
        if audio_times[0]+.8 <= row['time'] <= audio_times[-1]-.8:
            grouped[int((row['time']-audio_times[0]-.8)//3)].append(row)
    windows = []
    for group in grouped.values():
        times = np.array([r['time'] for r in group])
        mouth = np.array([r['measurements']['mouth_openness'] for r in group])
        if len(group) < minimum or times[-1]-times[0] < 1.8 or max(np.diff(times)) > .31 or mouth.std() < .015:
            continue
        if times[0]-.8 < audio_times[0] or times[-1]+.8 > audio_times[-1]:
            continue
        windows.append({'start_seconds': float(times[0]), 'end_seconds': float(times[-1]),
            'times': times.tolist(), 'mouth': mouth.tolist(),
            'audio': {str(offset): np.interp(times+offset, audio_times, energy).tolist()
                      for offset in (0., *OFFSETS)}})
    return {'windows': windows, 'reason': None if windows else 'Insufficient visible speech with audio context'}


def sequence(group, length=60):
    """Resample only inside a verified continuous window, with timestamps retained."""
    times = np.array([r['time'] for r in group])
    values = np.array([[r['measurements'][key] for key in MEASURES] + r['pose'] +
                       np.asarray(r['geometry']).reshape(-1).tolist() + r['visibility']
                       for r in group], dtype=float)
    # Individual eye size/opening varies; retain raw levels in summary features.
    values[:, :2] /= np.maximum(np.quantile(values[:, :2], .8, axis=0), .05)
    grid = np.linspace(times[0], times[-1], length)
    return np.stack([np.interp(grid, times, column) for column in values.T], axis=1).astype('float32')


def extract_shared(video, mode='legacy', include_mouth=False):
    if mode not in ('legacy', 'dense', 'dense_unsmoothed'):
        raise ValueError('Unknown motion extraction mode')
    started = time.monotonic()
    interval = .1 if mode == 'legacy' else .04
    cv2.setNumThreads(1)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1 if mode == 'dense' else 2,
        output_facial_transformation_matrixes=True)
    tracker = FaceTracker()
    tracks, audio_tracks = defaultdict(list), defaultdict(list)
    previous_gray = flow_gray = None
    flow_time = None
    sampled = rejected = 0
    timings = {'landmarks': 0., 'optical_flow': 0., 'measurements': 0.}
    mouth_frames = defaultdict(list)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for index, timestamp, frame in iter_sampled_frames(video, interval):
            sampled += 1
            h, w = frame.shape[:2]
            scale = min(1., 640/max(h, w))
            image = cv2.resize(frame, (round(w*scale), round(h*scale)))
            h, w = image.shape[:2]
            tick = time.monotonic()
            detected = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), round(timestamp*1000))
            timings['landmarks'] += time.monotonic()-tick
            points = [np.array([[p.x*w, p.y*h, p.z*w] for p in face]) for face in detected.face_landmarks]
            boxes = []
            for face in points:
                low, high = face[:, :2].min(0), face[:, :2].max(0)
                boxes.append((*low, *(high-low)))
            ids = tracker.update(boxes)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            do_flow = mode == 'legacy' or flow_time is None or timestamp-flow_time >= .1-1e-6
            for face, box, track, matrix in zip(points, boxes, ids, detected.facial_transformation_matrixes, strict=True):
                left_width = np.linalg.norm(face[33, :2]-face[133, :2])
                right_width = np.linalg.norm(face[362, :2]-face[263, :2])
                if min(left_width, right_width) < 6 or min(box[2:]) < 35:
                    rejected += 1
                    continue
                tick = time.monotonic()
                measurements = measure(face)
                rotation = np.asarray(matrix)[:3, :3]
                pose = cv2.Rodrigues(rotation)[0].flatten()
                outside = np.mean((face[:, 0]<0)|(face[:, 0]>=w)|(face[:, 1]<0)|(face[:, 1]>=h))
                patch = gray[max(0, int(box[1])):min(h, int(box[1]+box[3])),
                             max(0, int(box[0])):min(w, int(box[0]+box[2]))]
                row = {'time': timestamp, 'frame_index': index, 'measurements': measurements,
                       'pose': pose.tolist(), 'area': box[2]*box[3]}
                # This precedes patch gates exactly as the original audio extractor does.
                audio_tracks[track].append(row)
                if not patch.size:
                    continue
                blur = float(cv2.Laplacian(patch, cv2.CV_32F).var())
                if mode != 'legacy' and (outside > .05 or blur < 10 or min(left_width, right_width)/max(left_width, right_width) < .35):
                    rejected += 1
                    continue
                geometry = normalize(face)[GEOMETRY]
                if mode != 'legacy':
                    center = (face[33]+face[263])/2
                    scale3 = max(float(np.linalg.norm(face[33]-face[263])), 1e-6)
                    # MediaPipe depth is relative, not a calibrated 3D reconstruction.
                    geometry = (((face-center) @ rotation)/scale3)[GEOMETRY, :2]
                row = {**row, 'geometry': geometry.tolist(), 'boundary': None,
                    'visibility': [float(outside), float(left_width/right_width), blur,
                                   float(patch.std()), float(patch.mean())]}
                timings['measurements'] += time.monotonic()-tick
                tick = time.monotonic()
                if mode == 'legacy':
                    row['boundary'] = boundary_flow(previous_gray, gray, face) if previous_gray is not None else None
                elif do_flow and flow_gray is not None:
                    small = cv2.resize(gray, (w//2, h//2))
                    scaled_points = face.copy(); scaled_points[:, :2] *= .5
                    flow = boundary_flow(flow_gray, small, scaled_points)
                    if flow is not None:
                        row['boundary'] = (np.asarray(flow)/max(timestamp-flow_time, 1e-6)).tolist()
                timings['optical_flow'] += time.monotonic()-tick
                tracks[track].append(row)
                if include_mouth:
                    # Similarity alignment to a stable face frame; mouth remains centered.
                    a, b = face[33, :2], face[263, :2]
                    direction = b-a; distance = max(float(np.linalg.norm(direction)), 1.)
                    c, s = direction/distance
                    matrix2 = np.array([[c, s], [-s, c]])*(64/distance)
                    center_mouth = (face[61, :2]+face[291, :2])/2
                    affine = np.c_[matrix2, np.array([48., 48.])-matrix2@center_mouth]
                    crop = cv2.warpAffine(gray, affine.astype('float32'), (96, 96), borderMode=cv2.BORDER_REFLECT_101)
                    mouth_frames[track].append((timestamp, crop))
            previous_gray = gray
            if do_flow:
                flow_gray = cv2.resize(gray, (w//2, h//2)); flow_time = timestamp
    tick = time.monotonic()
    audio, audio_reason = audio_envelope(video)
    timings['audio'] = time.monotonic()-tick
    primary = max(tracks, key=lambda key: sum(r['area'] for r in tracks[key])) if tracks else None
    audio_primary = max(audio_tracks, key=lambda key: sum(r['area'] for r in audio_tracks[key])) if audio_tracks else None
    grouped = defaultdict(list)
    for row in tracks.get(primary, []):
        grouped[int(row['time']//WINDOW_SECONDS)].append(row)
    windows = []
    for group in grouped.values():
        if len(group)<MIN_SAMPLES or group[-1]['time']-group[0]['time']<1.8 or max(np.diff([r['time'] for r in group]))>.31:
            continue
        features = window_features(group, audio)
        if mode != 'legacy':
            # Flow is calculated at 10 Hz, independently of the eye sample rate.
            flows = [r['boundary'] for r in group if r['boundary'] is not None]
            if len(flows) >= 10:
                from .motion import statistics
                features['boundary'] = statistics(flows).tolist()
        windows.append({'track_id': primary, 'start_seconds': group[0]['time'],
            'end_seconds': group[-1]['time'], 'samples': len(group), 'features': features,
            **({'sequence': sequence(group).tolist()} if mode != 'legacy' else {})})
    speech = speech_windows(audio_tracks.get(audio_primary, []), audio, audio_reason)
    mouths = []
    if include_mouth:
        for window in windows:
            candidates = [(t, crop) for t, crop in mouth_frames.get(primary, [])
                          if window['start_seconds'] <= t <= window['end_seconds']]
            if len(candidates) >= 29:
                start = (len(candidates)-29)//2
                mouths.append(np.stack([crop for _, crop in candidates[start:start+29]]))
            else:
                mouths.append(np.empty((0, 96, 96), dtype='uint8'))
    timings['total'] = time.monotonic()-started
    return {'schema_version': 2, 'mode': mode, 'sampling_interval_seconds': interval,
        'sampled_frames': sampled, 'usable_tracks': len(tracks), 'quality_rejections': rejected,
        'windows': windows, 'speech': speech, 'audio_reason': audio_reason,
        'timings_seconds': timings, 'mouths': mouths}
