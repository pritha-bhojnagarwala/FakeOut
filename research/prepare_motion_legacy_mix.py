"""Add genuine domain diversity to the fast 10 Hz feature comparison."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

from .extract_motion_upgrade import digest_text
from .full_ffpp import digest, write_json
from .motion_shared import extract_shared


def extract_job(job):
    video, directory, config = job
    path = Path(directory)/(digest_text(video['video_id'])+'.json')
    if path.exists():
        record = json.loads(path.read_text())
        if record['provenance'] != config or record['video'] != video:
            raise ValueError('Mixed legacy record changed')
        return
    if digest(video['video_path']) != video['video_sha256']:
        raise ValueError('Genuine video changed')
    data = extract_shared(video['video_path'], mode='legacy'); data.pop('mouths', None)
    write_json(path, {'video': video, 'provenance': config, **data})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = args.output/'records'; records.mkdir(exist_ok=True)
    parent_config = Path('runs/motion_v2/config.json')
    original = json.loads(parent_config.read_text())
    for key, name in [('extractor_sha256', 'motion.py'), ('tracker_sha256', 'face_tracking.py'), ('measurements_sha256', 'motion_measurements.py')]:
        if original[key] != digest(Path(__file__).with_name(name)):
            raise ValueError('Original extraction dependency changed')
    inventory_path = Path('runs/motion_upgrade_v1/inventory.json')
    videos = json.loads(inventory_path.read_text())
    config = {'mode': 'legacy', 'source_config_sha256': digest(parent_config),
        'shared_extractor_sha256': digest(Path(__file__).with_name('motion_shared.py')),
        'inventory_sha256': digest(inventory_path),
        'note': 'Original FF++ 10 Hz records plus exactly matching shared extraction on genuine LAV-DF train/dev.'}
    config_path = args.output/'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Mixed feature configuration changed')
    write_json(config_path, config)
    count = 0
    for path in sorted(Path('runs/motion_v2/records').glob('*.json')):
        record = json.loads(path.read_text())
        if record['provenance'] != original:
            raise ValueError('Original record provenance changed')
        destination = records/(digest_text(record['video']['video_id'])+'.json')
        if not destination.exists():
            write_json(destination, {**record, 'parent_provenance': original, 'provenance': config})
        count += 1
    if count != 8000:
        raise ValueError('Expected all 8000 original train/val records')
    external = [v for v in videos if v.get('domain') == 'LAV-DF']
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(extract_job, (v, str(records), config)) for v in external]
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            if completed % 100 == 0:
                print('Fast 10 Hz genuine diversity extraction', completed, '/', len(external), flush=True)
    write_json(args.output/'status.json', {'state': 'complete', 'completed': count+len(external), 'test_evaluated': False})
    if args.train_output and not (args.train_output/'report.json').exists():
        subprocess.run([sys.executable, '-u', '-m', 'src.train_motion_upgrade',
            '--features', str(args.output), '--output', str(args.train_output)], check=True)


if __name__ == '__main__':
    main()
