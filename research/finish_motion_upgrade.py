"""Continue completed extraction into training, with explicit failure handling."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def wait_for(path, state):
    last = None
    while True:
        if path.exists():
            status = json.loads(path.read_text())
            if status.get('state') == 'failed':
                raise RuntimeError(f'Upstream extraction failed: {path}')
            if status.get('state') == state:
                return
            value = status.get('completed')
            if value != last:
                print('Training coordinator waits for', path.parent.name, value, '/', status.get('expected', '?'), flush=True)
                last = value
        time.sleep(10)


def main():
    wait_for(Path('runs/motion_upgrade_v1/status.json'), 'extraction_complete')
    processes = []
    try:
        mouth_status = Path('runs/motion_mouth_speech_v1/status.json')
        if not mouth_status.exists() or json.loads(mouth_status.read_text()).get('state') != 'complete':
            processes.append(subprocess.Popen([sys.executable, '-u', '-m', 'src.extract_mouth_speech',
                '--features', 'runs/motion_upgrade_v1', '--output', 'runs/motion_mouth_speech_v1'], start_new_session=True))
        if not Path('runs/motion_upgrade_legacy_mixed_heads_v1/report.json').exists():
            mixed = subprocess.Popen([sys.executable, '-u', '-m', 'src.prepare_motion_legacy_mix',
                '--output', 'runs/motion_upgrade_legacy_mix_v1', '--train-output', 'runs/motion_upgrade_legacy_mixed_heads_v1'], start_new_session=True)
            processes.append(mixed)
        if not Path('runs/motion_upgrade_dense_heads_v1/report.json').exists():
            subprocess.run([sys.executable, '-u', '-m', 'src.train_motion_upgrade',
                '--features', 'runs/motion_upgrade_v1', '--output', 'runs/motion_upgrade_dense_heads_v1'], check=True)
        if processes:
            # The mouth process, if started, is first. Wait until its records
            # are complete before fitting its classifier.
            wait_for(mouth_status, 'complete')
        if not Path('runs/motion_mouth_speech_head_v1/report.json').exists():
            subprocess.run([sys.executable, '-u', '-m', 'src.train_mouth_motion',
                '--features', 'runs/motion_mouth_speech_v1', '--output', 'runs/motion_mouth_speech_head_v1'], check=True)
        if not Path('runs/motion_upgrade_hybrid_v1/report.json').exists():
            subprocess.run([sys.executable, '-u', '-m', 'src.train_motion_hybrid',
                '--base', 'runs/motion_upgrade_dense_heads_v1', '--mouth', 'runs/motion_mouth_speech_head_v1',
                '--output', 'runs/motion_upgrade_hybrid_v1'], check=True)
        for process in processes:
            if process.wait():
                raise RuntimeError('A comparison worker failed; inspect coordinator warnings')
        for name in ('motion_upgrade_legacy_heads_v2', 'motion_upgrade_legacy_mixed_heads_v1',
                     'motion_upgrade_dense_heads_v1', 'motion_upgrade_hybrid_v1'):
            subprocess.run([sys.executable, '-u', '-m', 'src.verify_motion_upgrade', '--run', 'runs/'+name], check=True)
        subprocess.run([sys.executable, '-u', '-m', 'src.evaluate_motion_candidates'], check=True)
        print('COMPLETE: all motion candidates trained, verified and compared. Final test untouched.', flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)


if __name__ == '__main__':
    main()
