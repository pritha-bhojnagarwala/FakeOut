"""Learn audio/visual timing consistency from genuine speech and controlled offsets."""
from collections import defaultdict
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from scipy.special import expit

from .face_tracking import FaceTracker
from .full_ffpp import digest
from .motion import INTERVAL, LANDMARKER, NAMES, audio_envelope, correlation, statistics
from .motion_measurements import measure
from .video_utils import iter_sampled_frames

OFFSETS = (-.8, -.6, -.4, -.2, .2, .4, .6, .8)


def extract_signals(video):
    """Use the same landmark settings and face-size gates as the motion branch."""
    cv2.setNumThreads(1)
    audio, reason = audio_envelope(video)
    if audio is None:
        return {'windows': [], 'reason': reason}
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=2,
        output_facial_transformation_matrixes=True)
    tracks = defaultdict(list)
    tracker = FaceTracker()
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for _, time, frame in iter_sampled_frames(video, INTERVAL):
            height, width = frame.shape[:2]
            scale = min(1., 640/max(height,width))
            image = cv2.resize(frame, (round(width*scale), round(height*scale)))
            height,width=image.shape[:2]
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),round(time*1000))
            points = [np.array([[p.x*width,p.y*height,p.z*width] for p in face]) for face in result.face_landmarks]
            boxes=[]
            for face in points:
                low,high=face[:,:2].min(0),face[:,:2].max(0)
                boxes.append((*low,*(high-low)))
            for face,box,track in zip(points,boxes,tracker.update(boxes),strict=True):
                if min(np.linalg.norm(face[33,:2]-face[133,:2]),np.linalg.norm(face[362,:2]-face[263,:2]))<6 or min(box[2:])<35:
                    continue
                tracks[track].append({'time':time,'mouth':measure(face)['mouth_openness'],'area':box[2]*box[3]})
    windows=[]
    if tracks:
        primary=max(tracks,key=lambda key:sum(r['area'] for r in tracks[key]))
        grouped = defaultdict(list)
        audio_times, energy = audio
        for row in tracks[primary]:
            if audio_times[0]+.8 <= row['time'] <= audio_times[-1]-.8:
                grouped[int((row['time']-audio_times[0]-.8)//3)].append(row)
        for rows in grouped.values():
            times = np.array([r['time'] for r in rows])
            mouth = np.array([r['mouth'] for r in rows])
            if len(rows)<20 or times[-1]-times[0]<1.8 or max(np.diff(times))>.31 or mouth.std()<.015:
                continue
            # A margin allows the same visual window to be used at every offset.
            if times[0]-.8<audio_times[0] or times[-1]+.8>audio_times[-1]:
                continue
            windows.append({'start_seconds':float(times[0]),'end_seconds':float(times[-1]),
                'times':times.tolist(),'mouth':mouth.tolist(),
                'audio':{str(offset):np.interp(times+offset,audio_times,energy).tolist() for offset in (0.,*OFFSETS)}})
    return {'windows':windows,'reason':None if windows else 'Insufficient visible speech with audio context'}


def alignment_features(mouth, activity):
    mouth,activity=np.asarray(mouth),np.asarray(activity)
    if activity.max()<=.002 or activity.std()<=.0005 or mouth.std()<.015:
        return None
    lags=[correlation(mouth[max(0,lag):len(mouth)+min(0,lag)],
                      activity[max(0,-lag):len(activity)-max(0,lag)]) for lag in range(-5,6)]
    return np.r_[lags,statistics(activity),statistics(mouth)]


def predict_lip_audio(video,model_path):
    model_path=Path(model_path)
    model=json.loads(model_path.read_text())
    if model['extractor_sha256']!=digest(Path(__file__)) or model['landmarker_sha256']!=digest(LANDMARKER):
        raise ValueError('Synchronization extractor differs from trained model')
    signals=extract_signals(video)
    windows = []
    features = []
    for window in signals['windows']:
        values=alignment_features(window['mouth'],window['audio']['0.0'])
        if values is not None:
            features.append(values)
            windows.append(window)
    base={'key':'lip_audio','name':NAMES['lip_audio']}
    if not features:
        return {**base,'status':'unavailable','score':None,'reason':signals['reason'] or 'Insufficient audible speech'}
    classifier=model['classifier']
    scores=expit(((np.array(features)-classifier['mean'])/classifier['scale'])@classifier['coefficients']+classifier['intercept'])
    score=float(scores.mean())
    return {**base,'status':'complete','score':score,'flagged':score>=model['threshold'],
        'decision_threshold':model['threshold'],'model_sha256':digest(model_path),
        'score_type':'uncalibrated audio/visual timing mismatch score',
        'intervals':[{'start_seconds':w['start_seconds'],'end_seconds':w['end_seconds'],'score':float(s)}
                     for w,s in zip(windows,scores,strict=True) if s>=model['window_threshold']]}
