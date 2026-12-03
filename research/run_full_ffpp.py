"""Supervise full FF++ download, preparation, and spatial training.

May attach to processes already started in this environment. It never launches
training from partial data, and it records a failure rather than silently
reducing the dataset. Resume by rerunning with the same arguments and no PIDs.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .full_ffpp import digest, read_protocol, write_json


def alive(pid):
    if not pid:
        return False
    path = Path(f'/proc/{pid}/stat')
    try:
        return path.read_text().split(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def read_state(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--existing-download-pid', type=int)
    parser.add_argument('--existing-preparation-pid', type=int)
    args = parser.parse_args()
    root, prepared, run = args.root.resolve(), args.prepared.resolve(), args.run.resolve()
    protocol = read_protocol(root)
    project = Path(__file__).resolve().parent.parent
    logs = root / 'logs'; logs.mkdir(exist_ok=True)
    status_path = root / 'pipeline_status.json'

    def status(stage, **extra):
        write_json(status_path, {'stage': stage, 'updated_unix': time.time(),
                   'protocol_sha256': digest(root / 'protocol.json'), **extra})

    def invoke(module, arguments, log):
        status(module, log=str(log))
        with log.open('a', buffering=1) as stream:
            return subprocess.run([sys.executable, '-u', '-m', module, *map(str, arguments)], cwd=project,
                                  stdout=stream, stderr=subprocess.STDOUT).returncode

    try:
        status('download_and_preparation_running', download_pid=args.existing_download_pid,
               preparation_pid=args.existing_preparation_pid)
        while alive(args.existing_download_pid):
            time.sleep(10)
        for attempt in range(3):
            state = read_state(root / 'download_status.json')
            if state.get('state') == 'complete' and state['completed'] == protocol['expected_videos']:
                break
            code = invoke('src.full_ffpp', ['download', '--root', root, '--reuse-roots',
                          project/'data/ffpp_grouped_v1/raw', project/'data/ffpp_final_v1/raw', project/'data/ffpp'], logs/'download_resume.log')
            if code == 0:
                break
        else:
            raise RuntimeError('Download still incomplete after three resume attempts')
        state = read_state(root / 'download_status.json')
        if state.get('state') != 'complete' or state['completed'] != protocol['expected_videos']:
            raise RuntimeError('Complete download verification missing')
        status('waiting_for_preprocessing', preparation_pid=args.existing_preparation_pid)
        while alive(args.existing_preparation_pid):
            time.sleep(10)
        if read_state(prepared / 'status.json').get('state') != 'complete':
            for attempt in range(3):
                if not invoke('src.prepare_full_ffpp', ['--root', root, '--output', prepared, '--workers', 3], logs/'prepare_resume.log'):
                    break
                status('retrying_preprocessing', attempt=attempt + 1)
            else:
                raise RuntimeError('Preprocessing failed after three resume attempts; training blocked')
        manifest = prepared / 'manifest.json'
        if not manifest.is_file() or read_state(prepared/'status.json').get('completed') != 10000:
            raise RuntimeError('Complete prepared inventory missing; training blocked')
        # Training itself validates split/crop leakage and prior-test exclusions.
        if (run / 'report.json').exists():
            status('complete', report=str(run / 'report.json'))
            return
        status('starting_training', manifest=str(manifest), run=str(run))
        for attempt in range(3):
            if not invoke('src.train_full_spatial', ['--manifest', manifest, '--output', run, '--epochs', 12,
                      '--patience', 3, '--threads', 4, '--batch-size', 32], logs/'training.log'):
                break
            # Never automatically repeat final-test evaluation after its lock.
            if (run / 'selection_lock.json').exists():
                raise RuntimeError('Failure after model selection lock; preserve test state for diagnosis')
            status('retrying_training_from_last_complete_epoch', attempt=attempt + 1)
        else:
            raise RuntimeError('Training failed after three attempts; inspect training.log')
        status('complete', report=str(run / 'report.json'))
    except Exception as error:
        status('failed', error=str(error))
        raise


if __name__ == '__main__':
    main()
