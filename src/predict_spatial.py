"""Video-level spatial inference with sampled evidence and explicit uncertainty."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from .face_tracking import FaceTracker
from .spatial import choose_device, load_checkpoint, checkpoint_hash
from .spatial_data import image_transform
from .video_utils import (DEFAULT_YUNET_MODEL, create_yunet_detector, detect_faces_yunet,
                          clip_face_box, crop_face, preprocess_face, get_video_info, iter_sampled_frames)


def aggregate_prediction(scores, threshold=.5, pilot=False):
    if not scores:
        return {'status': 'no_usable_faces', 'prediction': 'inconclusive', 'spatial_score': None,
                'provisional_threshold_label': None}
    if not np.isfinite(scores).all() or any(not 0 <= score <= 1 for score in scores):
        raise ValueError('Scores must be finite and in [0,1]')
    score = float(np.mean(scores))
    label = 'manipulated' if score >= threshold else 'authentic'
    return {'status': 'pilot_unvalidated' if pilot else 'complete',
            'prediction': 'inconclusive' if pilot else label, 'spatial_score': score,
            'provisional_threshold_label': label if pilot else None}


def temporal_result(run, checkpoint_path, segments):
    from .train_temporal import MINIMUM, WINDOW, TemporalModel

    lock_path = run / 'test_selection_lock.json'
    checkpoint = run / 'best.pt'
    lock = json.loads(lock_path.read_text())
    if (checkpoint_hash(lock_path) != (run / 'test_selection_lock.sha256').read_text().strip()
            or checkpoint_hash(checkpoint) != lock['checkpoint_sha256']
            or checkpoint_hash(checkpoint_path) != lock['spatial_checkpoint_sha256']):
        raise ValueError('Temporal selection lock does not match the supplied checkpoints')
    windows = [segment[i:i + WINDOW] for segment in segments for i in range(0, len(segment), WINDOW)
               if len(segment[i:i + WINDOW]) >= MINIMUM]
    if not windows:
        return {'status': 'insufficient_evidence', 'score': None, 'windows': 0}
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if saved['epoch'] != lock['epoch'] or saved['window'] != WINDOW:
        raise ValueError('Temporal checkpoint metadata does not match the selection lock')
    model = TemporalModel().eval()
    model.load_state_dict(saved['model_state_dict'])
    scores = []
    with torch.inference_mode():
        for start in range(0, len(windows), 128):
            batch = windows[start:start + 128]
            lengths = torch.tensor([len(window) for window in batch])
            features = torch.stack([torch.stack(window + [window[-1]] * (WINDOW - len(window)))
                                    for window in batch])
            scores.extend(model(features, lengths).sigmoid().tolist())
    score = float(np.mean(scores))
    return {'status': 'complete', 'score': score, 'windows': len(windows),
            'decision_threshold': lock['threshold'], 'checkpoint_sha256': lock['checkpoint_sha256'],
            'score_type': 'uncalibrated mean of GRU window scores'}


def frequency_result(report_path, video_path, fps_override=None, start_offset=0):
    from scipy.special import expit
    from .train_frequency_fft import INTERVAL, extract

    report = json.loads(report_path.read_text())
    if report['interval_seconds'] != INTERVAL:
        raise ValueError('Frequency model sampling interval does not match inference')
    variant = report['results']['dct_fft']
    threshold = variant['metrics']['overall']['threshold']
    features = extract({'video_path': video_path, 'fps_override': fps_override, 'start_offset': start_offset})
    if features is None:
        return {'status': 'insufficient_evidence', 'score': None,
                'sampling_interval_seconds': INTERVAL}
    model = variant['model']
    score = float(expit(((features - model['mean']) / model['scale'])
                        @ model['coefficients'] + model['intercept']))
    if not np.isfinite(score):
        raise ValueError('Nonfinite frequency score')
    return {'status': 'complete', 'score': score, 'decision_threshold': threshold,
            'sampling_interval_seconds': INTERVAL,
            'score_type': 'uncalibrated DCT + FFT logistic regression score',
            'model_report_sha256': checkpoint_hash(report_path)}


def recheck_phase(index):
    """Visit halfway points of progressively finer partitions of the interval."""
    if index < 1:
        raise ValueError('Recheck index must be positive')
    fraction, weight = 0., .5
    while index:
        fraction += (index % 2) * weight
        index //= 2
        weight /= 2
    return fraction


def predict_video(video_path, checkpoint_path, device, interval=None, min_valid_frames=3,
                  temporal_run=None, frequency_report=None, fps_override=None, start_offset=0, recheck=False, recheck_index=1, motion_model=None, lip_audio_model=None):
    if min_valid_frames < 1:
        raise ValueError('min_valid_frames must be positive')
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    settings = checkpoint['detector']
    interval = settings['interval_seconds'] if interval is None else interval
    detector = create_yunet_detector(score_threshold=settings['score_threshold'])
    tracker = FaceTracker()
    transform = image_transform()
    info = get_video_info(video_path)
    info['reported_fps'] = info['fps']
    if fps_override is not None:
        info['fps'] = fps_override
        info['duration'] = info['frame_count'] / fps_override
    records, scores = [], []
    segments = defaultdict(list)
    previous_steps = {}
    sampled = iter_sampled_frames(video_path, interval, fps_override, start_offset)
    try:
        for frame_index, timestamp, frame in sampled:
            detections = detect_faces_yunet(frame, detector, settings.get('max_detection_size'))
            valid = [(i, clip_face_box(frame, d['bbox_xywh'])) for i, d in enumerate(detections)]
            valid = [(i, box) for i, box in valid if box is not None]
            track_ids = dict(zip(
                (index for index, _ in valid),
                tracker.update([box for _, box in valid]),
                strict=True,
            ))
            primary = max(valid, key=lambda item: item[1][2]*item[1][3]) if valid else None
            frame_score = None
            for i, detection in enumerate(detections):
                detection['face_index'] = i
                detection['track_id'] = track_ids.get(i)
                detection['selected_for_spatial'] = primary is not None and i == primary[0]
                detection['spatial_score'] = None
            if primary is not None:
                i, box = primary
                rgb_float = preprocess_face(crop_face(frame, box))
                rgb_bytes = (rgb_float*255).round().clip(0,255).astype('uint8')
                tensor = transform(Image.fromarray(rgb_bytes)).unsqueeze(0).to(device)
                with torch.inference_mode():
                    embedding = model.encode(tensor)
                    frame_score = float(torch.sigmoid(model.classifier(embedding))[0, 0].cpu())
                    if temporal_run is not None:
                        track = track_ids[i]
                        step = len(records)
                        if previous_steps.get(track) != step - 1:
                            segments[track].append([])
                        segments[track][-1].append(embedding[0].cpu())
                        previous_steps[track] = step
                if not np.isfinite(frame_score):
                    raise RuntimeError('Nonfinite inference score')
                detections[i]['spatial_score'] = frame_score
                detections[i]['crop_bbox_xywh'] = list(box)
                scores.append(frame_score)
            records.append({'frame_index': frame_index, 'timestamp_seconds_estimated': timestamp,
                            'detections': detections, 'spatial_score': frame_score,
                            'status': 'analyzed' if frame_score is not None else 'no_usable_face'})
    finally:
        sampled.close()
    if not records:
        raise ValueError('Video contains no decodable frames')
    threshold = checkpoint['decision_threshold']
    overall = aggregate_prediction(scores, threshold, checkpoint['pilot_training_only'])
    if scores and len(scores) < min_valid_frames:
        overall.update(status='insufficient_evidence', prediction='inconclusive', provisional_threshold_label=None)
    warnings = [
        'Uncalibrated model scores are not proof of authenticity or manipulation.',
        'Scores use only the largest valid face in each sampled frame; background faces are not classified.',
        'Track IDs are estimated within this video and can split or switch when faces overlap or disappear.',
        'Timestamps are estimated from frame index / reported FPS, not presentation timestamps.',
        'The timeline shows spatial samples. No temporal suspicious intervals are inferred.',
    ]
    if checkpoint['pilot_training_only']:
        warnings.append('This checkpoint was trained on one related source pair without validation or test data. All predictions remain inconclusive; threshold labels are debugging output only.')
    temporal = {'status': 'unavailable', 'score': None, 'reason': 'Temporal model requires one-second sample spacing'}
    if temporal_run is not None and interval == settings['interval_seconds']:
        temporal = temporal_result(temporal_run, checkpoint_path,
                                   [segment for track in segments.values() for segment in track])
    frequency = {'status': 'unavailable', 'score': None}
    if frequency_report is not None:
        frequency = frequency_result(frequency_report, video_path, fps_override, start_offset)
    motion = {'status': 'unavailable', 'score': None}
    if motion_model is not None:
        from .predict_motion_shared import predict_motion_and_audio
        motion = predict_motion_and_audio(video_path, motion_model, lip_audio_model)
    elif lip_audio_model is not None:
        from .lip_audio_classifier import predict_lip_audio
        audio_check = predict_lip_audio(video_path, lip_audio_model)
        checks = [item for item in motion.get('classifiers', []) if item['key'] != 'lip_audio']
        motion['classifiers'] = checks + [audio_check]
    result = {'schema_version': 1, 'video_id': hashlib.sha256(Path(video_path).read_bytes()).hexdigest(),
            'video_path': str(Path(video_path).resolve()), 'video_metadata': info,
            'model': {'architecture': checkpoint['architecture'], 'checkpoint_sha256': checkpoint_hash(checkpoint_path),
                      'epoch': checkpoint['epoch'], 'pilot_training_only': checkpoint['pilot_training_only']},
            'processing_status': overall['status'], 'prediction': overall['prediction'],
            'spatial_score': overall['spatial_score'], 'score_type': 'uncalibrated mean of per-frame primary-face sigmoid scores',
            'decision_threshold': threshold, 'threshold_selection': checkpoint.get('threshold_selection'),
            'provisional_threshold_label': overall['provisional_threshold_label'],
            'minimum_valid_frames': min_valid_frames, 'valid_frames': len(scores),
            'detector': {'model': DEFAULT_YUNET_MODEL.name, 'threshold': settings['score_threshold'],
                         'max_detection_size': settings.get('max_detection_size')},
            'sampling_interval_seconds': interval, 'frames': records,
            'suspicious_samples': [{'frame_index': r['frame_index'], 'timestamp_seconds_estimated': r['timestamp_seconds_estimated'], 'score': r['spatial_score']}
                                   for r in records if r['spatial_score'] is not None and r['spatial_score'] >= threshold],
            'suspicious_intervals': [],
            'branches': {'spatial': {'status': overall['status'], 'score': overall['spatial_score']},
                         'temporal': temporal,
                         'frequency': frequency,
                         'motion': motion},
            'warnings': warnings}


    result['sampling'] = {'fps_override': fps_override, 'start_offset_seconds': start_offset}
    result['recheck'] = {'status': 'not_requested'}
    if recheck:
        if records:
            phase = recheck_phase(recheck_index)
            shifted = predict_video(video_path, checkpoint_path, device, interval, min_valid_frames,
                                    temporal_run, frequency_report, fps_override,
                                    start_offset + interval * phase, False)
            if frequency_report is not None:
                shifted['branches']['frequency'] = frequency_result(
                    frequency_report, video_path, fps_override, start_offset + .5 * phase)
            shifted['branches']['motion'] = motion
            result['recheck'] = {'status': 'complete', 'reason': 'user_requested_shifted_sampling', 'pass_index': recheck_index,
                                 'result': shifted}
        else:
            result['recheck'] = {'status': 'insufficient_evidence'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    parser.add_argument('--temporal-run', type=Path)
    parser.add_argument('--frequency-report', type=Path)
    parser.add_argument('--motion-model', type=Path)
    parser.add_argument('--lip-audio-model', type=Path)
    parser.add_argument('--interval', type=float)
    parser.add_argument('--fps-override', type=float)
    parser.add_argument('--start-offset', type=float, default=0)
    parser.add_argument('--recheck', action='store_true')
    parser.add_argument('--recheck-index', type=int, default=1)
    parser.add_argument('--min-valid-frames', type=int, default=3)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output file; existing predictions are preserved')
    if args.threads <= 0:
        raise ValueError('threads must be positive')
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    print('Device:', device, flush=True)
    result = predict_video(args.video, args.checkpoint, device, args.interval, args.min_valid_frames, args.temporal_run,
                           args.frequency_report, args.fps_override, args.start_offset, args.recheck, args.recheck_index, args.motion_model, args.lip_audio_model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key:result[key] for key in ['processing_status','prediction','spatial_score','valid_frames']}, indent=2))
    print('Output:', args.output)


if __name__ == '__main__':
    main()
