"""Versioned extraction of dense motion sequences without accessing final tests."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np

from .full_ffpp import digest, read_protocol, write_json
from .motion import LANDMARKER
from .motion_shared import extract_shared


def inventory():
    manifest_path = Path('data/spatial/full_local_v1/manifest.json')
    manifest = json.loads(manifest_path.read_text())
    protocol = read_protocol(Path('data/ffpp_full_v1'))
    if manifest['protocol_sha256'] != digest('data/ffpp_full_v1/protocol.json'):
        raise ValueError('Manifest protocol mismatch')
    expected = {v['video_id']: v for v in protocol['videos']}
    videos = [v for v in manifest['videos'] if v['split'] in ('train', 'val')]
    if Counter(v['split'] for v in videos) != {'train': 6000, 'val': 2000}:
        raise ValueError('Expected complete core train/validation inventory')
    for video in videos:
        if any(video[k] != expected[video['video_id']][k] for k in ('split', 'label', 'source_ids', 'group_id')):
            raise ValueError('Source split changed')
    # Additional genuine footage is an explicit domain experiment. Official dev
    # never enters training; the independent test archive remains unopened.
    speech = json.loads(Path('data/lavdf/speech_protocol.json').read_text())['videos']
    for split, cap in [('train', 2000), ('dev', 1000)]:
        candidates = sorted((v for v in speech if v['split'] == split),
                            key=lambda v: digest_text(v['file']))[:cap]
        for row in candidates:
            key = 'lavdf:'+row['file']
            videos.append({'video_id': key, 'group_id': key, 'source_ids': [key],
                'split': 'train' if split == 'train' else 'external_val', 'label': 0,
                'manipulation_type': 'youtube', 'compression': 'external', 'domain': 'LAV-DF',
                'video_path': str((Path('data/lavdf/raw')/row['file']).resolve()),
                'video_sha256': digest(Path('data/lavdf/raw')/row['file'])})
    return videos


def digest_text(value):
    import hashlib
    return hashlib.sha256(('motion-upgrade-2026:'+value).encode()).hexdigest()


def extract_job(job):
    video, destination, config = job
    name = digest_text(video['video_id'])
    path, arrays_path = Path(destination)/(name+'.json'), Path(destination)/(name+'.npz')
    if path.exists():
        record = json.loads(path.read_text())
        if record['provenance'] != config or record['video'] != video or digest(arrays_path) != record['arrays_sha256']:
            raise ValueError('Existing record provenance changed')
        return str(path)
    if digest(video['video_path']) != video['video_sha256']:
        raise ValueError('Video checksum changed')
    result = extract_shared(video['video_path'], mode=config['mode'], include_mouth=True)
    sequences = np.array([w.pop('sequence') for w in result['windows']], dtype='float32')
    mouths = result.pop('mouths')
    # Store image windows separately without pickle; each crop is a 29-frame
    # contiguous central excerpt for a future speech-pretrained encoder.
    arrays = {'sequences': sequences}
    arrays.update({f'mouth_{i}': value for i, value in enumerate(mouths)})
    np.savez_compressed(arrays_path, **arrays)
    write_json(path, {'provenance': config, 'video': video, **result,
                     'arrays_path': str(arrays_path.resolve()), 'arrays_sha256': digest(arrays_path)})
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--mode', choices=['dense', 'dense_unsmoothed'], default='dense')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use one to eight workers')
    args.output.mkdir(parents=True, exist_ok=True)
    records = args.output/'records'; records.mkdir(exist_ok=True)
    videos = inventory()
    config = {'schema_version': 1, 'mode': args.mode, 'interval': .04,
        'landmarker_sha256': digest(LANDMARKER), 'manifest_sha256': digest('data/spatial/full_local_v1/manifest.json'),
        'protocol_sha256': digest('data/ffpp_full_v1/protocol.json'),
        'source_sha256': {name: digest(Path(__file__).with_name(name)) for name in
            ('motion_shared.py', 'motion.py', 'motion_measurements.py', 'face_tracking.py', 'video_utils.py')},
        'inventory_sha256': digest_text(json.dumps(videos, sort_keys=True)),
        'additional_genuine_train': 2000, 'external_genuine_validation': 1000}
    config_path = args.output/'extraction_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Existing extraction config changed')
    write_json(config_path, config); write_json(args.output/'inventory.json', videos)
    started = time.monotonic(); failures = []; paths = []
    print('Dense extraction starts:', len(videos), 'videos, 25 Hz target,', args.workers, 'workers', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_job, (v, str(records), config)): v for v in videos}
        for future in as_completed(futures):
            try:
                paths.append(future.result())
            except Exception as error:
                failures.append({'video_id': futures[future]['video_id'], 'error': str(error)})
            completed = len(paths)+len(failures)
            if completed % 25 == 0 or completed == len(videos):
                state = {'state': 'extracting', 'completed': completed, 'expected': len(videos),
                         'failures': failures, 'elapsed_seconds': time.monotonic()-started}
                write_json(args.output/'status.json', state)
                print('Dense extraction', completed, '/', len(videos), 'failures', len(failures),
                      'elapsed', round(state['elapsed_seconds']), 'seconds', flush=True)
    write_json(args.output/'status.json', {'state': 'failed' if failures else 'extraction_complete',
        'completed': len(paths), 'expected': len(videos), 'failures': failures, 'test_evaluated': False})
    if failures:
        raise RuntimeError('Inspect extraction failures before training')


if __name__ == '__main__':
    main()
