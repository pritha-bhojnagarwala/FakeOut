"""Frozen mouth embeddings per track, with explicit native-rate eligibility."""
import json
from pathlib import Path
import numpy as np
import torch
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .mouth_speech import WEIGHTS,load_encoder,encode
from .robust_common import RUN,initialize,lock_config


def main():
    m=initialize();out=RUN/'mouth';out.mkdir(exist_ok=True);torch.set_num_threads(1)
    if (out/'status.json').exists() and json.loads((out/'status.json').read_text())['state']=='complete':return
    config={'weights_sha256':digest(WEIGHTS),'source_sha256':digest(__file__),
        'mouth_encoder_sha256':digest(Path(__file__).with_name('mouth_speech.py')),
        'extraction_config_sha256':digest(RUN/'extraction_config.json'),'maximum_windows_per_track':3,
        'pretraining':'Unchanged LRW mouth encoder; no downstream weights imported.'}
    lock_config(out/'config.json',config)
    model=load_encoder('cpu');model.tcn=torch.nn.Identity();model=model.to('mps')
    for number,v in enumerate(m['videos'],1):
        key=digest_text(v['video_id']);path=out/(key+'.json')
        record=json.loads((RUN/'features'/(key+'.json')).read_text())
        assert digest(record['arrays_path'])==record['arrays_sha256']
        if path.exists():
            value=json.loads(path.read_text());assert value['config']==config and value['arrays_sha256']==record['arrays_sha256']
        else:
            from collections import defaultdict
            tracks=defaultdict(list)
            with np.load(record['arrays_path'],allow_pickle=False) as arrays:
                for i,w in enumerate(record['motion']['windows']):
                    if arrays[f'mouth_{i}'].shape==(29,96,96):tracks[w['track_id']].append(i)
                chosen=[ids[i] for ids in tracks.values() for i in np.unique(np.linspace(0,len(ids)-1,min(3,len(ids))).astype(int))]
                vectors=encode(model,[arrays[f'mouth_{i}'] for i in chosen]) if chosen else []
            write_json(path,{'config':config,'arrays_sha256':record['arrays_sha256'],'windows':[
                {**{k:record['motion']['windows'][i][k] for k in ('track_id','primary_track','start_seconds','end_seconds')},'features':value.tolist()}
                for i,value in zip(chosen,vectors,strict=True)]})
        if number%100==0:
            write_json(out/'status.json',{'state':'encoding','completed':number,'expected':len(m['videos'])})
            print('Robust mouth embeddings',number,'/',len(m['videos']),flush=True)
    write_json(out/'status.json',{'state':'complete','completed':len(m['videos']),'expected':len(m['videos'])})


if __name__=='__main__':main()
