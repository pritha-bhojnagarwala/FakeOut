"""Create a small training-only blink review sheet without inventing event labels."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .video_utils import create_yunet_detector, detect_faces_yunet, clip_face_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    selected = []
    for path in sorted((args.features/'records').glob('*.json')):
        record = json.loads(path.read_text())
        if record['video']['split'] == 'train' and record['video']['label'] == 0 and record['windows']:
            selected.append(record)
        if len(selected) == 3:
            break
    detector = create_yunet_detector(score_threshold=.85)
    fig, axes = plt.subplots(3, 9, figsize=(18, 7))
    rows = []
    for i, record in enumerate(selected):
        with np.load(record['arrays_path'], allow_pickle=False) as data:
            sequences = data['sequences']
        window_index, point_index = min(((j, int(values[:, :2].mean(1).argmin())) for j, values in enumerate(sequences)),
            key=lambda pair: sequences[pair[0], pair[1], :2].mean())
        window = record['windows'][window_index]
        grid = np.linspace(window['start_seconds'], window['end_seconds'], 60)
        center = grid[point_index]
        cap = cv2.VideoCapture(record['video']['video_path'])
        fps = cap.get(cv2.CAP_PROP_FPS)
        for column, delta in enumerate(np.arange(-4, 5)*.08):
            timestamp = max(0., center+delta); index = int(round(timestamp*fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, index); valid, frame = cap.read()
            axis = axes[i, column]; axis.axis('off')
            if valid:
                boxes = [clip_face_box(frame, face['bbox_xywh']) for face in detect_faces_yunet(frame, detector, 640)]
                box = max((b for b in boxes if b is not None), key=lambda b: b[2]*b[3], default=None)
                if box:
                    x, y, w, h = box; frame = frame[y:y+h, x:x+w]
                axis.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axis.set_title(f'{i+1}.{column+1} · {index/fps:.2f}s', fontsize=9)
            rows.append({'item': f'{i+1}.{column+1}', 'video_id': record['video']['video_id'],
                         'video_path': record['video']['video_path'], 'frame_index': index,
                         'timestamp_seconds': index/fps, 'eyes_state': '', 'reviewer': '', 'notes': ''})
        cap.release()
    fig.suptitle('Training-only blink-event review: open / partial / closed / unscorable', fontsize=13)
    fig.tight_layout(); fig.savefig(args.output/'blink-review.png', dpi=140); plt.close(fig)
    with (args.output/'blink-review.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    main()
