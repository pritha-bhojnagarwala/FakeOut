"""Incrementally encode completed dense records; wait for extraction completion."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .full_ffpp import digest, write_json
from .mouth_speech import WEIGHTS, encode, load_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {'weights_sha256': digest(WEIGHTS), 'encoder_source_sha256': digest(Path(__file__).with_name('mouth_speech.py')),
        'pretraining': 'Official LRW visual speech recognition, no FF++ weights',
        'mouth_windows_per_video': 3, 'frames_per_window': 29,
        'minimum_effective_hz': 23,
        'extraction_script_sha256': digest(__file__),
        'preprocessing': 'MediaPipe eye-line similarity aligned mouth-centered 96px crop; central88; /255; mean.421 std.165',
        'limitation': 'Our MediaPipe alignment differs from the upstream 68-landmark mean-face alignment.'}
    config_path = args.output/'config.json'
    prior = json.loads(config_path.read_text()) if config_path.exists() else config
    if prior != config:
        legacy = {k: v for k, v in config.items() if k not in ('minimum_effective_hz', 'extraction_script_sha256')}
        if prior != legacy:
            raise ValueError('Mouth encoder provenance changed')
        write_json(args.output/'eligibility_migration.json', {'prior': prior, 'current': config,
            'reason': 'Enforce source sampling eligibility before classifier fitting; reuse only exactly matching eligible windows.'})
        print('Correcting cached mouth eligibility for low-FPS videos; eligible embeddings are reused.', flush=True)
    write_json(config_path, config)
    model = load_encoder()
    seen = set(); completed = 0
    while True:
        paths = sorted((args.features/'records').glob('*.json'))
        for path in paths:
            if path.name in seen:
                continue
            record = json.loads(path.read_text())
            output = args.output/path.name
            if digest(record['arrays_path']) != record['arrays_sha256']:
                raise ValueError('Dense arrays changed')
            with np.load(record['arrays_path'], allow_pickle=False) as arrays:
                candidates = [i for i, window in enumerate(record['windows'])
                    if arrays[f'mouth_{i}'].shape == (29, 96, 96)
                    and (window['samples']-1)/(window['end_seconds']-window['start_seconds']) >= 23]
                chosen = [candidates[i] for i in np.unique(np.linspace(0, len(candidates)-1, min(3, len(candidates))).astype(int))] if candidates else []
                clips = [arrays[f'mouth_{i}'] for i in chosen]
            previous = None
            if output.exists():
                previous = json.loads(output.read_text())
                if previous['source_arrays_sha256'] != record['arrays_sha256'] or previous['provenance'] not in (config, prior):
                    raise ValueError('Existing mouth record changed')
            expected = [(record['windows'][i]['start_seconds'], record['windows'][i]['end_seconds']) for i in chosen]
            actual = [(w['start_seconds'], w['end_seconds']) for w in previous['windows']] if previous else None
            if previous is None or actual != expected:
                values = encode(model, clips) if clips else []
                write_json(output, {'video': record['video'], 'provenance': config,
                    'source_arrays_sha256': record['arrays_sha256'],
                    'windows': [{**{k: record['windows'][i][k] for k in ('start_seconds', 'end_seconds')},
                                 'features': value.tolist()} for i, value in zip(chosen, values, strict=True)]})
            elif previous['provenance'] != config:
                previous['provenance'] = config
                write_json(output, previous)
            seen.add(path.name); completed += 1
            if completed % 25 == 0:
                write_json(args.output/'status.json', {'state': 'encoding', 'completed': completed})
                print('Speech-pretrained mouth encoding', completed, 'videos', flush=True)
        status_path = args.features/'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get('state') == 'failed':
            raise ValueError('Dense extraction failed')
        if status.get('state') == 'extraction_complete' and len(seen) == status['expected']:
            write_json(args.output/'status.json', {'state': 'complete', 'completed': completed, 'test_evaluated': False})
            break
        time.sleep(5)


if __name__ == '__main__':
    main()
