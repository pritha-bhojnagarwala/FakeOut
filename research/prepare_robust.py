"""Resumable extraction of new measurements from training/validation only."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time
import numpy as np
from .full_ffpp import digest,write_json
from .extract_motion_upgrade import digest_text
from .robust_common import ROOT,RUN,initialize,lock_config
from .robust_frequency import extract as frequency_extract
from .robust_motion_extract import extract as motion_extract


def job(task):
    video,config=task;assert video['split'] in ('train','val')
    key=digest_text(video['video_id']);record=RUN/'features'/f'{key}.json';arrays=record.with_suffix('.npz')
    if record.exists():
        saved=json.loads(record.read_text());assert saved['config']==config and saved['video']==video
        assert digest(arrays)==saved['arrays_sha256'];return saved['motion']['diagnostics']
    assert digest(video['video_path'])==video['video_sha256']
    motion=motion_extract(video['video_path']);sequences=np.asarray([w.pop('sequence') for w in motion['windows']],dtype='float32')
    mouths=motion.pop('mouths');frequency,windows=frequency_extract(video['video_path'])
    values={'sequences':sequences,'frequency':frequency}
    values.update({f'mouth_{i}':v for i,v in enumerate(mouths)})
    temp=arrays.with_suffix('.tmp.npz');np.savez_compressed(temp,**values);temp.replace(arrays)
    write_json(record,{'video':video,'config':config,'motion':motion,'frequency_windows':windows,
        'arrays_path':str(arrays),'arrays_sha256':digest(arrays)})
    return motion['diagnostics']


def main():
    manifest=initialize();(RUN/'features').mkdir(exist_ok=True)
    names=('prepare_robust.py','robust_common.py','robust_frequency.py','robust_motion_extract.py',
           'robust_tracking.py','motion.py','motion_shared.py','motion_measurements.py','video_utils.py','train_frequency.py')
    config={'protocol_sha256':digest(RUN/'protocol.json'),
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in names}}
    lock_config(RUN/'extraction_config.json',config)
    completed=0;failures=[];begun=time.monotonic()
    print('ROBUST V2: preparing',len(manifest['videos']),'train/validation videos, two CPU workers; no test fitting.',flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        tasks={pool.submit(job,(v,config)):v for v in manifest['videos']}
        for future in as_completed(tasks):
            try:future.result();completed+=1
            except Exception as error:failures.append({'video_id':tasks[future]['video_id'],'error':repr(error)})
            if (completed+len(failures))%25==0:
                state={'state':'extracting','completed':completed,'expected':len(tasks),'failures':failures,'seconds':time.monotonic()-begun}
                write_json(RUN/'feature_status.json',state);print('Robust motion/frequency inputs',completed,'/',len(tasks),'errors',len(failures),flush=True)
    write_json(RUN/'feature_status.json',{'state':'failed' if failures else 'complete','completed':completed,'expected':len(tasks),'failures':failures})
    if failures:raise RuntimeError('Resolve extraction errors before fitting')


if __name__=='__main__':main()
