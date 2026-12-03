"""Extract timestamped facial measurements for motion classifier development."""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .full_ffpp import digest, write_json
from .video_utils import iter_sampled_frames
from .face_tracking import FaceTracker


def measure(points):
    """Use dimensionless ratios to reduce dependence on image size."""
    def distance(a, b):
        return float(np.linalg.norm(points[a, :2] - points[b, :2]))

    def ratio(a, b, c, d):
        return distance(a, b) / max(distance(c, d), 1e-6)

    left = ratio(159, 145, 33, 133)
    right = ratio(386, 374, 362, 263)
    mouth_width = max(distance(61, 291), 1e-6)
    # Iris position within the line between eye corners, in eye-width units.
    def iris_position(iris, a, b):
        axis = points[b, :2] - points[a, :2]
        return float(np.dot(points[iris, :2] - points[a, :2], axis) /
                     max(float(np.dot(axis, axis)), 1e-6))

    return {
        'left_eye_openness': left, 'right_eye_openness': right,
        'mouth_openness': distance(13, 14) / mouth_width,
        'mouth_width_to_face': ratio(61, 291, 234, 454),
        'left_iris_position': iris_position(468, 33, 133),
        'right_iris_position': iris_position(473, 362, 263),
        'brow_left_height': ratio(105, 159, 33, 133),
        'brow_right_height': ratio(334, 386, 362, 263),
        'nose_to_chin': ratio(1, 152, 234, 454),
    }


def extract(video, model, interval=.1):
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=2, output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    records = []
    tracker = FaceTracker()
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for frame_index, timestamp, frame in iter_sampled_frames(video, interval):
            height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                               round(timestamp * 1000))
            faces = []
            for i, landmarks in enumerate(result.face_landmarks):
                points = np.array([[p.x * width, p.y * height, p.z * width] for p in landmarks])
                faces.append({
                    'measurements': measure(points),
                    'landmarks': points.tolist(),
                    'blendshapes': {s.category_name: s.score for s in result.face_blendshapes[i]},
                    'transform': result.facial_transformation_matrixes[i].tolist(),
                })
            boxes = []
            for face in faces:
                xy = np.asarray(face['landmarks'])[:, :2]
                low, high = xy.min(axis=0), xy.max(axis=0)
                boxes.append((*low, *(high-low)))
            for face, track in zip(faces, tracker.update(boxes), strict=True):
                face['track_id'] = track
            records.append({'frame_index': frame_index, 'timestamp_seconds': timestamp, 'faces': faces})
    return {'video_sha256': digest(video), 'landmarker_sha256': digest(model),
            'interval_seconds': interval, 'frames': records,
            'measurement_status': 'development', 'classifier_flags': []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('models/face_landmarker.task'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = extract(args.video, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(len(report['frames']), 'samples;', sum(bool(r['faces']) for r in report['frames']), 'with faces')


if __name__ == '__main__':
    main()
