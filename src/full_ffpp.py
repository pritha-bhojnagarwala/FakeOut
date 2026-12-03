"""Locked inventory and resumable download of every core FF++ c23/c40 video.

Run plan first. Downloads never overwrite existing files and are journalled by
SHA256. All variants of a source pair share one split. Previously observed
sources are excluded from the new final test, including past validation/test.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import urllib.error
import urllib.request

from .download_ffpp_subset import BASE_URL, download_one

METHODS = ('youtube', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures')
COMPRESSIONS = ('c23', 'c40')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def build_inventory(pairs, seen_sources, seed=2026, test_pairs=100, val_pairs=100):
    pairs = [sorted(pair) for pair in pairs]
    flat = [s for pair in pairs for s in pair]
    if (not pairs or any(len(p) != 2 for p in pairs) or
            any(not isinstance(s, str) or len(s) != 3 or not s.isdigit() for s in flat) or
            len(flat) != len(set(flat))):
        raise ValueError('Expected disjoint official source pairs with three-digit IDs')
    rng = random.Random(seed)
    unseen = [p for p in sorted(pairs) if not set(p) & set(seen_sources)]
    rng.shuffle(unseen)
    if test_pairs < 1 or val_pairs < 1 or len(unseen) < test_pairs or len(pairs) <= test_pairs + val_pairs:
        raise ValueError('Insufficient independent source pairs')
    test = {tuple(p) for p in unseen[:test_pairs]}
    development = [p for p in sorted(pairs) if tuple(p) not in test]
    rng.shuffle(development)
    val = {tuple(p) for p in development[:val_pairs]}
    rows = []
    for pair in sorted(pairs):
        split = 'test' if tuple(pair) in test else 'val' if tuple(pair) in val else 'train'
        group = 'source_' + '_'.join(pair)
        for method in METHODS:
            names = pair if method == 'youtube' else ['_'.join(pair), '_'.join(pair[::-1])]
            for compression in COMPRESSIONS:
                for name in names:
                    category = 'original_sequences' if method == 'youtube' else 'manipulated_sequences'
                    rows.append({'file': f'{category}/{method}/{compression}/videos/{name}.mp4',
                                 'video_id': f'{method}:{name}:{compression}',
                                 'label': int(method != 'youtube'), 'manipulation_type': method,
                                 'compression': compression, 'source_ids': [name] if method == 'youtube' else pair,
                                 'group_id': group, 'split': split})
    return rows


def plan(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new dataset directory')
    with urllib.request.urlopen(BASE_URL + 'misc/filelist.json', timeout=60) as response:
        raw = response.read(1024 * 1024)
    pairs = json.loads(raw)
    if len(pairs) != 500:
        raise ValueError('Core FF++ must contain 500 source pairs')
    seen, prior = set(args.additional_seen_sources), {}
    for path in args.prior_manifests:
        data = json.loads(path.read_text())
        seen.update(s for v in data['videos'] for s in v['source_ids'])
        prior[str(path.resolve())] = digest(path)
    rows = build_inventory(pairs, seen)
    output.mkdir(parents=True)
    (output / 'official_filelist.json').write_bytes(raw)
    protocol = {'schema_version': 1, 'scope': 'Every core FF++ video; four methods, c23+c40. No raw, FaceShifter or DFD extensions.',
                'seed': 2026, 'expected_videos': 10000, 'source_groups': 500,
                'split_pairs': {'train': 300, 'val': 100, 'test': 100},
                'previously_observed_source_ids': sorted(seen), 'prior_manifest_sha256': prior,
                'official_filelist_sha256': hashlib.sha256(raw).hexdigest(), 'videos': rows,
                'training_policy': 'ImageNet initialization; balanced real/fake and equal fake methods; source-group split; validation-only checkpoint selection.',
                'test_policy': 'No test scoring until model/threshold are locked. Test sources excluded from every prior observed dataset.',
                'sampling_interval_seconds': 1.0, 'maximum_training_crops_per_video_per_epoch': 8,
                'limitations': ['Custom source-group splits, not the official benchmark split.',
                               'Different source IDs can still show the same identity; identity independence is unverified.',
                               'More data does not guarantee almost zero mistakes.']}
    write_json(output / 'protocol.json', protocol)
    (output / 'protocol.sha256').write_text(digest(output / 'protocol.json') + '\n')
    print('Locked', len(rows), 'video files;', len(seen), 'previous sources excluded from final test', flush=True)


def read_protocol(root):
    if digest(root / 'protocol.json') != (root / 'protocol.sha256').read_text().strip():
        raise ValueError('Locked protocol changed')
    return json.loads((root / 'protocol.json').read_text())


def download(args):
    root = args.root.resolve()
    protocol = read_protocol(root)
    raw = root / 'raw'
    raw.mkdir(exist_ok=True)
    journal = root / 'downloads.jsonl'
    completed = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            path = raw / row['file']
            if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
                raise ValueError('Previously downloaded file changed: ' + str(path))
            completed[row['file']] = row
    expected = {v['file'] for v in protocol['videos']}
    if not set(completed) <= expected:
        raise ValueError('Download journal has files outside locked inventory')

    def fetch(relative):
        path = raw / relative
        if path.exists():
            # A successful download can precede a journal flush on interruption.
            # Do not trust such a file automatically or overwrite it.
            raise FileExistsError('Unjournalled existing file; inspect before resuming: ' + str(path))
        for source in args.reuse_roots:
            existing = source / relative
            if existing.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(existing, path)
                return {'file': relative, 'bytes': path.stat().st_size, 'sha256': digest(path), 'reused_from': str(existing.resolve())}
        for attempt in range(4):
            if shutil.disk_usage(root).free < 8 * 1024**3:
                raise RuntimeError('Less than 8 GiB free; stopping without deleting data')
            try:
                return download_one(raw, relative)
            except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError) as error:
                if isinstance(error, ValueError) and not str(error).startswith('Incomplete download:'):
                    raise
                if attempt == 3:
                    raise
                delay = min(30, 2 ** (attempt + 1))
                if isinstance(error, urllib.error.HTTPError) and error.headers.get('Retry-After', '').isdigit():
                    delay = min(60, int(error.headers['Retry-After']))
                time.sleep(delay)

    failures, started = [], time.time()
    pending = [v['file'] for v in protocol['videos'] if v['file'] not in completed]
    def status(state):
        write_json(root / 'download_status.json', {'state': state, 'expected': len(expected), 'completed': len(completed),
                   'bytes': sum(r['bytes'] for r in completed.values()), 'failures': failures,
                   'elapsed_this_invocation_seconds': time.time() - started, 'updated_unix': time.time()})
    status('running')
    with journal.open('a', buffering=1) as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, relative): relative for relative in pending}
        for future in as_completed(futures):
            relative = futures[future]
            try:
                row = future.result()
                stream.write(json.dumps(row) + '\n')
                completed[relative] = row
            except Exception as error:
                failures.append({'file': relative, 'error': str(error)})
                print('FAILED', relative, str(error), flush=True)
            if len(completed) % 25 == 0 or failures:
                status('running')
                print(f'{len(completed)}/{len(expected)} files; {sum(r["bytes"] for r in completed.values()) / 1024**3:.2f} GiB', flush=True)
    status('complete' if not failures and len(completed) == len(expected) else 'incomplete')
    if failures or len(completed) != len(expected):
        raise RuntimeError('Incomplete download; inspect status and resume. Training is blocked.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('plan')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prior-manifests', nargs='+', type=Path, required=True)
    p.add_argument('--additional-seen-sources', nargs='*', default=['469', '481'],
                   help='Sources used for prior access checks outside prepared datasets.')
    p = commands.add_parser('download')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reuse-roots', nargs='*', type=Path, default=[])
    p.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    (plan if args.command == 'plan' else download)(args)


if __name__ == '__main__':
    main()
