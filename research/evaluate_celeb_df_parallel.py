"""Resume a locked Celeb-DF evaluation using disjoint native inference workers."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import torch

from .full_ffpp import digest, write_json
from .predict_spatial import predict_video


def job(task):
    video,destination=task
    torch.set_num_threads(1);cv2.setNumThreads(1)
    path=Path(destination)/(hashlib.sha256(video['video_id'].encode()).hexdigest()+'.json')
    assert digest(video['video_path'])==video['video_sha256']
    if path.exists():
        assert json.loads(path.read_text())['video']==video
        return
    result=predict_video(Path(video['video_path']),Path('runs/spatial_full_local_fresh_v1/selected.pt'),torch.device('cpu'),
        temporal_run=Path('runs/temporal_gru_v1'),frequency_report=Path('runs/frequency_fft_v1/report.json'),
        motion_model=Path('runs/motion_upgrade_hybrid_v1/model.json'))
    write_json(path,{'video':video,'result':result})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();torch.set_num_threads(1)
    # The original evaluator retains responsibility for protocol preparation,
    # label mapping, artifact locking and the final primary report.
    directory=Path('runs/celeb_df_v2_frozen_v1')
    lock_path=directory/'selection_lock.json';lock=json.loads(lock_path.read_text())
    assert lock['dataset']=='Celeb-DF v2'
    assert digest(args.archive)==lock['archive_sha256']
    assert all(digest(p)==h for p,h in lock['files_sha256'].items())
    driver={'driver_sha256':digest(__file__),'primary_selection_lock_sha256':digest(lock_path),
        'manifest_sha256':digest(directory/'manifest.json'),
        'note':'Resume only: disjoint video tasks use the unchanged deployed predictor; model weights, thresholds, official cohort and prior records are preserved.'}
    driver_path=directory/'parallel_driver.json'
    if driver_path.exists():assert json.loads(driver_path.read_text())==driver
    else:write_json(driver_path,driver)
    videos=json.loads((directory/'manifest.json').read_text())['videos']
    records=directory/'predictions';assert len({v['video_id'] for v in videos})==len(videos)
    failures=[];completed=0;start=time.monotonic()
    print('Resuming Celeb-DF v2 with',args.workers,'disjoint video workers; frozen model artifacts unchanged.',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(job,(v,str(records))):v for v in videos}
        for future in as_completed(futures):
            try:future.result();completed+=1
            except Exception as error:
                failures.append({'video_id':futures[future]['video_id'],'error':repr(error)});print('ERROR',failures[-1],flush=True)
            write_json(directory/'status.json',{'state':'evaluating','completed':completed,'expected':len(videos),
                'failures':failures,'elapsed_seconds_since_parallel_resume':time.monotonic()-start})
            if completed%10==0:print('Celeb-DF v2 parallel',completed,'/',len(videos),'failures',len(failures),flush=True)
    if failures:raise RuntimeError('Resolve failed video tasks before reporting')
    assert digest(__file__)==driver['driver_sha256']
    # All predictions now exist. Re-run the unchanged original evaluator to
    # verify provenance and generate its report entirely from checked caches.
    subprocess.run([sys.executable,'-u','-m','src.evaluate_celeb_df','--archive',str(args.archive)],check=True)


if __name__=='__main__':main()
