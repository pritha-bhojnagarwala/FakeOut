"""Download the user-provided LAV-DF Drive inventory with resumable parts."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import re
import threading
import time

import gdown
from .full_ffpp import digest, write_json


def main():
    root = Path('data/lavdf')
    files = json.loads((root/'drive_inventory.json').read_text())
    archive = root/'archives'
    archive.mkdir(exist_ok=True)
    completed, progress, failures = {}, {}, []
    lock = threading.Lock()
    def download(file):
        name = file['path']
        if not re.fullmatch(r'LAV-DF\.zip\.\d{3}', name):
            raise ValueError('Unexpected archive part name')
        path = archive/name
        sidecar = path.with_suffix(path.suffix+'.sha256')
        if path.exists():
            if sidecar.exists() and digest(path) != sidecar.read_text().strip():
                raise ValueError('Previously completed archive part changed')
        else:
            def update(received, total):
                with lock:
                    progress[name] = {'bytes': received, 'expected_bytes': total}
            print('Downloading', name, flush=True)
            result = gdown.download(id=file['id'], output=str(path), resume=True,
                use_cookies=False, quiet=True, timeout=60, retries=3, progress=update)
            if result is None or not path.is_file():
                raise RuntimeError('Download did not publish an archive part')
        if path.stat().st_size < 1024:
            raise ValueError('Archive part is unexpectedly small')
        checksum = digest(path)
        sidecar.write_text(checksum+'\n')
        return {'file': name, 'bytes': path.stat().st_size, 'sha256': checksum, 'drive_id': file['id']}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {pool.submit(download, f): f for f in files}
        while pending:
            done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                file = pending.pop(future)
                try:
                    row = future.result();completed[row['file']] = row
                    print('Completed', row['file'], flush=True)
                except Exception as error:
                    failures.append({'file': file['path'], 'error': str(error)})
                    print('Failed', file['path'], str(error), flush=True)
            with lock:
                active = {k:v for k,v in progress.items() if k not in completed}
            write_json(root/'download_status.json', {'state': 'downloading' if pending else 'complete' if not failures else 'failed',
                'completed': len(completed), 'expected': len(files), 'parts': list(completed.values()),
                'active': active, 'failures': failures})
            print('Download progress',len(completed),'/',len(files),'completed parts',flush=True)
    if failures:
        raise RuntimeError('Download incomplete; see download_status.json')


if __name__ == '__main__':
    main()
