"""Download a deterministic, balanced FF++ c23 subset from an approved server.

Use only with dataset access and acceptance of the FaceForensics++ terms.
Related original IDs and both manipulation directions are downloaded together.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import tempfile
import urllib.request

BASE_URL = 'http://kaldir.vc.in.tum.de/faceforensics/v3/'


def reserved_pairs(reservation, filelist):
    pairs = reservation['source_pairs']
    excluded = set(reservation['excluded_source_ids'])
    available = {tuple(sorted(pair)) for pair in filelist}
    used = set()
    for pair in pairs:
        if len(pair) != 2 or any(not isinstance(x,str) or not x.isdigit() for x in pair):
            raise ValueError('Invalid reserved source-pair format')
        if len(set(pair)) != 2 or set(pair) & (excluded | used):
            raise ValueError('Reserved source pairs overlap previous sources or each other')
        if tuple(sorted(pair)) not in available:
            raise ValueError('Reserved pair missing from official source list')
        used.update(pair)
    if len(pairs)<5:
        raise ValueError('Reserve at least five independent source pairs')
    return pairs


def select_pairs(filelist, count, excluded, seed):
    candidates = []
    used = set(excluded)
    shuffled = list(filelist)
    random.Random(seed).shuffle(shuffled)
    for pair in shuffled:
        if len(pair) != 2 or any(not isinstance(x, str) or not x.isdigit() for x in pair):
            raise ValueError('Unexpected source-pair format')
        if len(set(pair)) != 2 or set(pair) & used:
            continue
        candidates.append(pair)
        used.update(pair)
        if len(candidates) == count:
            return candidates
    raise ValueError('Not enough independent source pairs after exclusions')


def download_one(output, relative):
    path = output / relative
    url = BASE_URL + relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Existing file would be overwritten: {path}')
    digest = hashlib.sha256()
    received = 0
    temp_name = None
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            expected = response.headers.get('Content-Length')
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.download_', delete=False) as stream:
                temp_name = Path(stream.name)
                while True:
                    chunk = response.read(1024*1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > 200*1024*1024:
                        raise ValueError(f'Unexpectedly large c23 video: {relative}')
                    digest.update(chunk)
                    stream.write(chunk)
        if received == 0 or (expected is not None and received != int(expected)):
            raise ValueError(f'Incomplete download: {relative}')
        # New output is exclusive to this run; originals are never overwritten.
        temp_name.rename(path)
        return {'file':relative, 'url':url, 'bytes':received, 'sha256':digest.hexdigest()}
    finally:
        if temp_name is not None and temp_name.exists():
            temp_name.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--exclude-source-ids', nargs='*', default=['585','599','469','481'])
    parser.add_argument('--reservation', type=Path, help='Download exactly a previously reserved final-evaluation selection.')
    args = parser.parse_args()
    if args.pairs < 5 or not 1 <= args.workers <= 4:
        raise ValueError('Use at least five pairs and one to four download workers')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new download directory')
    with urllib.request.urlopen(BASE_URL+'misc/filelist.json', timeout=30) as response:
        raw = response.read(1024*1024)
        filelist = json.loads(raw)
    reservation = json.loads(args.reservation.read_text()) if args.reservation else None
    pairs = reserved_pairs(reservation, filelist) if reservation else select_pairs(filelist, args.pairs, set(args.exclude_source_ids), args.seed)
    output.mkdir(parents=True)
    (output/'filelist.json').write_bytes(raw)
    selection = {'server':BASE_URL,'seed':reservation['selection_seed'] if reservation else args.seed,
                 'excluded_source_ids':reservation['excluded_source_ids'] if reservation else args.exclude_source_ids,
                 'source_pairs':pairs,'compression':'c23','manipulation':'Deepfakes',
                 'purpose':'reserved_final_evaluation' if reservation else 'training_subset',
                 'reservation_sha256':hashlib.sha256(args.reservation.read_bytes()).hexdigest() if reservation else None,
                 'expected_original_videos':2*len(pairs),'expected_manipulated_videos':2*len(pairs)}
    (output/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    files = []
    for a,b in pairs:
        files += [f'original_sequences/youtube/c23/videos/{a}.mp4',
                  f'original_sequences/youtube/c23/videos/{b}.mp4',
                  f'manipulated_sequences/Deepfakes/c23/videos/{a}_{b}.mp4',
                  f'manipulated_sequences/Deepfakes/c23/videos/{b}_{a}.mp4']
    results, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, output, relative):relative for relative in files}
        for future in as_completed(futures):
            relative = futures[future]
            try:
                result = future.result()
                results.append(result)
                print(f'{len(results)}/{len(files)} {relative} {result["bytes"]} bytes',flush=True)
            except Exception as error:
                failed.append({'file':relative,'error':str(error)})
                print('FAILED:',relative,str(error),flush=True)
    report = {**selection,'files':sorted(results,key=lambda r:r['file']),'failed':failed,
              'total_bytes':sum(r['bytes'] for r in results)}
    (output/'download_report.json').write_text(json.dumps(report,indent=2)+'\n')
    if failed:
        raise RuntimeError(f'{len(failed)} downloads failed; see download_report.json. Do not train on an incomplete selection.')
    print('COMPLETE:',len(results),'videos;',report['total_bytes'],'bytes',flush=True)


if __name__ == '__main__':
    main()
