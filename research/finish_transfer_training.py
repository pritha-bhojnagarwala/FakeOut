"""Finish local adaptation stages, then invoke the separately sealed evaluation."""
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1'


def wait_for(path,warnings=None):
    while not path.exists():
        if warnings and warnings.exists() and 'Traceback' in warnings.read_text():raise RuntimeError('Training stage failed: '+str(warnings))
        time.sleep(15)


def run(module,args=(),warning='pipeline-warnings.log'):
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLCONFIGDIR':str(RUN/'matplotlib')}
    with (RUN/warning).open('a') as err:
        subprocess.run([sys.executable,'-u','-m',module,*map(str,args)],cwd=ROOT,env=env,stderr=err,check=True)


def main():
    os.chdir(ROOT)
    print('Transfer coordinator waiting for validation-selected spatial weights.',flush=True)
    wait_for(RUN/'spatial/selection_lock.json',RUN/'spatial-warnings.log')
    wait_for(RUN/'motion_features/status.json',RUN/'feature-warnings.log')
    status=json.loads((RUN/'motion_features/status.json').read_text());assert status['state']=='extraction_complete'
    if not (RUN/'mouth_features/status.json').exists() or json.loads((RUN/'mouth_features/status.json').read_text())['state']!='complete':
        run('src.extract_mouth_speech',['--features',RUN/'motion_features','--output',RUN/'mouth_features'],'mouth-warnings.log')
    env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLCONFIGDIR':str(RUN/'matplotlib')}
    with (RUN/'motion-warnings.log').open('a') as err:
        motion=subprocess.Popen([sys.executable,'-u','-m','src.train_transfer_motion'],cwd=ROOT,env=env,stderr=err,start_new_session=True)
    try:
        run('src.train_transfer_temporal',warning='temporal-warnings.log')
        if motion.wait():raise RuntimeError('Motion adaptation failed; inspect its warnings')
    finally:
        if motion.poll() is None:os.killpg(motion.pid,signal.SIGTERM)
    wait_for(RUN/'frequency/selection_lock.json',RUN/'frequency-warnings.log')
    print('All four transfer candidates selected using validation. Beginning sealed comparisons.',flush=True)
    run('src.evaluate_transfer',warning='evaluation-warnings.log')
    print('COMPLETE transfer experiment and source-holdout evaluation.',flush=True)


if __name__=='__main__':main()
