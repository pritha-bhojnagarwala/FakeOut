"""Prepare frequency and dense motion inputs for adaptation; never open test."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time

import cv2
from .extract_motion_upgrade import extract_job,digest_text
from .full_ffpp import digest,write_json
from .train_frequency_fft import extract

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1'


def job(task):
    video,config=task;cv2.setNumThreads(1)
    assert video['split'] in ('train','val')
    path=RUN/'frequency_features'/(digest_text(video['video_id'])+'.json')
    if not path.exists():
        vector=extract(video)
        write_json(path,{'video':video,'source_sha256':digest(video['video_path']),
            'features':vector.tolist() if vector is not None else None,'config':config})
    else:
        cached=json.loads(path.read_text());assert cached['config']==config and cached['source_sha256']==video['video_sha256']
    if video['domain']=='Celeb-DF':extract_job((video,str(RUN/'motion_features/records'),config))
    return video['domain']


def main():
    while not (RUN/'manifest.json').exists():time.sleep(15)
    manifest=json.loads((RUN/'manifest.json').read_text())
    videos=[v for v in manifest['videos'] if v['domain']!='FF++']
    config={'mode':'dense','protocol_sha256':digest(RUN/'protocol.json'),
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('motion_shared.py','motion.py','motion_measurements.py','face_tracking.py','video_utils.py','train_frequency_fft.py','train_frequency.py')},
        'manifest_sha256':digest(RUN/'manifest.json')}
    for p in (RUN/'motion_features/records',RUN/'frequency_features'):p.mkdir(parents=True,exist_ok=True)
    cpath=RUN/'motion_features/extraction_config.json'
    if cpath.exists():assert json.loads(cpath.read_text())==config
    else:write_json(cpath,config)
    completed=0;dense=0;failures=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(job,(v,config)):v for v in videos}
        for f in as_completed(futures):
            try:domain=f.result();completed+=1;dense+=domain=='Celeb-DF'
            except Exception as e:
                failures.append({'video_id':futures[f]['video_id'],'error':repr(e)});print('FEATURE ERROR',failures[-1],flush=True)
            if (completed+len(failures))%25==0:
                write_json(RUN/'feature_status.json',{'state':'extracting','completed':completed,'expected':len(videos),'failures':failures})
                print('Transfer frequency/motion inputs',completed,'/',len(videos),'failures',len(failures),flush=True)
    write_json(RUN/'feature_status.json',{'state':'failed' if failures else 'complete','completed':completed,'expected':len(videos),'failures':failures})
    write_json(RUN/'motion_features/status.json',{'state':'failed' if failures else 'extraction_complete','completed':dense,'expected':sum(v['domain']=='Celeb-DF' for v in videos),'test_evaluated':False})
    if failures:raise RuntimeError('Resolve input failures before fitting')
    print('COMPLETE transfer features; fresh holdout remains sealed.',flush=True)


if __name__=='__main__':main()
