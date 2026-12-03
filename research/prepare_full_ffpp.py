"""Resume per-video preprocessing while the full FF++ download progresses."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .full_ffpp import digest, read_protocol, write_json


def prepare_one(job):
    # Imports in workers; avoid starting the PyTorch runtime for download polling.
    import cv2
    from .video_utils import create_yunet_detector, process_video, DEFAULT_YUNET_MODEL
    cv2.setNumThreads(1)
    row, root, output, downloaded = job
    output = Path(output)
    key = row['video_id'].replace(':', '_')
    result_path = output / 'videos' / (key + '.json')
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result['video']['video_sha256'] != downloaded['sha256']:
            raise ValueError('Video changed after preprocessing')
        for sample in result['samples']:
            if digest(output / sample['crop_path']) != sample['crop_sha256']:
                raise ValueError('Prepared crop changed')
        return result
    folder = output / 'crops' / key
    if folder.exists():
        raise FileExistsError('Unrecorded crop folder; inspect before retry: ' + str(folder))
    work = Path(tempfile.mkdtemp(prefix=key + '_', dir=output / 'pending'))
    detector = create_yunet_detector(score_threshold=.85)
    process_video(Path(root) / 'raw' / row['file'], work, detector, 1., DEFAULT_YUNET_MODEL, 640)
    preprocessing = json.loads((work / 'manifest.json').read_text())
    samples = []
    for frame in preprocessing['frames']:
        valid = [d for d in frame['detections'] if d['crop_status'] == 'saved']
        if not valid:
            continue
        selected = max(valid, key=lambda d: d['crop_bbox_xywh'][2] * d['crop_bbox_xywh'][3])
        path = work / selected['crop_path']
        samples.append({**{k: row[k] for k in ['video_id', 'label', 'split', 'group_id']},
                        'frame_index': frame['frame_index'],
                        'timestamp_seconds_estimated': frame['timestamp_seconds_estimated'],
                        'crop_path': (folder / selected['crop_path']).relative_to(output).as_posix(),
                        'crop_sha256': digest(path), 'detection_confidence': selected['confidence']})
    video = {**row, 'video_path': str((Path(root) / 'raw' / row['file']).resolve()),
             'video_sha256': downloaded['sha256'], 'selected_primary_crops': len(samples),
             'sampled_frames': len(preprocessing['frames']),
             'frames_without_detections': sum(not f['detections'] for f in preprocessing['frames']),
             'preprocessing_manifest': (folder / 'manifest.json').relative_to(output).as_posix()}
    result = {'video': video, 'samples': samples}
    # Publish one finished folder and its result; interruption never looks complete.
    work.rename(folder)
    write_json(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    protocol = read_protocol(root)
    output.mkdir(parents=True, exist_ok=True)
    for name in ['crops', 'videos', 'pending']:
        (output / name).mkdir(exist_ok=True)
    provenance = {'protocol_sha256': digest(root / 'protocol.json'), 'sampling_interval_seconds': 1.,
                  'threshold': .85, 'max_detection_size': 640}
    if (output / 'provenance.json').exists():
        if json.loads((output / 'provenance.json').read_text()) != provenance:
            raise ValueError('Preprocessing provenance changed')
    else:
        write_json(output / 'provenance.json', provenance)
    by_file = {v['file']: v for v in protocol['videos']}
    done, failures = set(), []
    # Already completed records get verified by the worker on resume.
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while len(done) < len(by_file):
            downloaded = {}
            journal = root / 'downloads.jsonl'
            if journal.exists():
                for line in journal.read_text().splitlines():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        # Last journal line may still be in flight.
                        continue
                    downloaded[row['file']] = row
            ready = [f for f in by_file if f in downloaded and f not in done]
            # Bounded queue, allowing prompt progress records and download-state checks.
            ready = ready[:args.workers * 8]
            futures = {pool.submit(prepare_one, (by_file[f], str(root), str(output), downloaded[f])): f for f in ready}
            for future in as_completed(futures):
                filename = futures[future]
                try:
                    result = future.result()
                    done.add(filename)
                    if len(done) % 10 == 0:
                        print('Prepared', len(done), '/', len(by_file), result['video']['video_id'], flush=True)
                except Exception as error:
                    failures.append({'file': filename, 'error': str(error)})
            write_json(output / 'status.json', {'state': 'failed' if failures else 'preparing', 'completed': len(done),
                       'expected': len(by_file), 'failures': failures, 'elapsed_seconds': time.time() - started,
                       'updated_unix': time.time()})
            if failures:
                raise RuntimeError('Preprocessing failure; see status.json. No training started.')
            if not ready:
                state_path = root / 'download_status.json'
                if state_path.exists() and json.loads(state_path.read_text())['state'] == 'incomplete':
                    raise RuntimeError('Download incomplete; resume download then preprocessing')
                time.sleep(5)
    from .spatial_data import validate_manifest
    results = [json.loads((output / 'videos' / (v['video_id'].replace(':', '_') + '.json')).read_text()) for v in protocol['videos']]
    manifest = {'schema_version': 1, 'dataset': 'FaceForensics++ core, all four methods', 'compression': 'c23+c40',
                'pilot_training_only': False, 'evaluation_only': False, 'seed': 2026,
                'interval_seconds': 1., 'detection_threshold': .85, 'detection_input_max_side': 640,
                'videos': [r['video'] for r in results], 'samples': [s for r in results for s in r['samples']],
                'label_convention': {'authentic': 0, 'manipulated': 1},
                'face_selection': 'Largest valid face per sampled frame; assumes primary subject is manipulated.',
                'split_method': 'Locked source pairs 60/20/20; previous sources excluded from final test; all compression/method variants grouped.',
                'protocol_sha256': provenance['protocol_sha256']}
    validate_manifest(manifest, require_holdout=True)
    write_json(output / 'manifest.json', manifest)
    write_json(output / 'status.json', {'state': 'complete', 'completed': len(done), 'expected': len(by_file),
               'crops': len(manifest['samples']), 'videos_with_less_than_three_crops': sum(v['selected_primary_crops'] < 3 for v in manifest['videos']),
               'failures': [], 'elapsed_seconds': time.time() - started, 'updated_unix': time.time()})
    print('Complete:', output / 'manifest.json', flush=True)


if __name__ == '__main__':
    main()
