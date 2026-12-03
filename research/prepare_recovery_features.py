"""Resumable GPU encoding with compact caches, no new image-crop directory."""
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
import torch
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .recovery_common import RUN,ENCODER,initialize
from .recovery_features import training_images,encode
from .spatial import load_checkpoint


def main():
    manifest=initialize();out=RUN/'features';out.mkdir(exist_ok=True)
    config={'protocol_sha256':digest(RUN/'protocol.json'),'encoder_sha256':digest(ENCODER),
        'source_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('prepare_recovery_features.py','recovery_features.py','train_temporal.py','video_utils.py','face_tracking.py','spatial.py')},
        'dense_minimum_native_fps':4,'rgb_images_saved':False}
    lock_config(RUN/'feature_config.json',config)
    samples=defaultdict(list)
    for s in manifest['samples']:samples[s['video_id']].append(s)
    torch.set_num_threads(2);device=torch.device('mps');assert torch.backends.mps.is_available()
    model,_=load_checkpoint(ENCODER,device)
    begun=time.monotonic()
    for number,v in enumerate(manifest['videos'],1):
        key=digest_text(v['video_id']);path=out/(key+'.json');arrays=path.with_suffix('.npz')
        if path.exists():
            record=json.loads(path.read_text());assert record['config']==config and record['video']==v and digest(arrays)==record['arrays_sha256']
        else:
            assert v['split'] in ('train','val') and digest(v['video_path'])==v['video_sha256']
            source=sorted(samples[v['video_id']],key=lambda s:s['frame_index'])
            images,frames,windows,info=training_images(v,source);features=encode(model,images,device)
            temp=arrays.with_suffix('.tmp.npz');np.savez_compressed(temp,features=features);temp.replace(arrays)
            write_json(path,{'config':config,'video':v,'frames':frames,'windows':windows,'sampling':info,
                'arrays_path':str(arrays),'arrays_sha256':digest(arrays)})
        if number%100==0 or number==len(manifest['videos']):
            write_json(RUN/'feature_status.json',{'state':'encoding','completed':number,'expected':len(manifest['videos']),'seconds':time.monotonic()-begun})
            print('Recovery encoder features',number,'/',len(manifest['videos']),'videos',flush=True)
    write_json(RUN/'feature_status.json',{'state':'complete','completed':len(manifest['videos']),'expected':len(manifest['videos'])})


if __name__=='__main__':main()
