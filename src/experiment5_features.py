"""Shared selected-encoder features for matched dense/sparse temporal experiments."""
from collections import defaultdict
import io,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .experiment5_common import ROOT,RUN,initialize,status
from .experiment5_dense import read_images
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .improvement_features import spectrum,crop_quality
from .improvement_models import BranchHead


def storage_pixels(pixels):
    """Match the dense JPEG92 storage transform for the sparse control too."""
    buf=io.BytesIO();Image.fromarray(pixels).save(buf,format='JPEG',quality=92);buf.seek(0)
    with Image.open(buf) as image:return np.asarray(image.convert('RGB')).copy()


def encode_images(encoder,frequency,images,device):
    transform=image_transform();features=[];spatial=[];freq=[]
    with torch.inference_mode():
        for i in range(0,len(images),64):
            batch=images[i:i+64];x=torch.stack([transform(Image.fromarray(p)) for p in batch]).to(device)
            f=encoder.encode(x);features.extend(f.cpu().numpy());spatial.extend(encoder.classifier(f).squeeze(1).sigmoid().cpu().tolist())
            if frequency is not None:
                maps=torch.tensor(np.asarray([spectrum(p) for p in batch]),device=device)
                freq.extend(frequency(maps).sigmoid().cpu().tolist())
    return np.asarray(features,dtype='float32').reshape(-1,512),np.asarray(spatial,dtype='float32'),np.asarray(freq,dtype='float32')


def make_record(encoder,frequency,images,r,device):
    features,spatial,freq=encode_images(encoder,frequency,images,device)
    quality=np.asarray([crop_quality(p) for p in images],dtype='float32').reshape(-1,4)
    return {'features':features,'spatial':spatial,'frequency':freq,'quality':quality}


def main():
    m=initialize();out=RUN/'features';out.mkdir(exist_ok=True);assert (RUN/'dense/config.json').exists()
    descriptor=json.loads((RUN/'encoders/selection.json').read_text());encoder_path=ROOT/descriptor['path']
    cfg={'encoder_sha256':digest(encoder_path),'dense_config_sha256':digest(RUN/'dense/config.json'),
        'source_sha256':digest(__file__),'frequency_checkpoint_sha256':digest(ROOT/'runs/improve_v4/branches/spectrum_cnn/best.pt'),
        'storage_match':'Both dense and sparse controls use the identical label-independent JPEG92 round-trip.'}
    lock_config(out/'config.json',cfg)
    if (out/'complete.json').exists():return
    torch.set_num_threads(2);assert torch.backends.mps.is_available();device=torch.device('mps')
    encoder,_=load_checkpoint(encoder_path,device);frequency=BranchHead('spectrum_cnn').to(device)
    frequency.load_state_dict(torch.load(ROOT/'runs/improve_v4/branches/spectrum_cnn/best.pt',map_location='cpu',weights_only=True)['state']);frequency.eval()
    samples=defaultdict(list)
    for s in m['samples']:samples[s['video_id']].append(s)
    for index,v in enumerate(m['videos'],1):
        p=out/digest_text(v['video_id']);meta=p.with_suffix('.json')
        if meta.exists():
            r=json.loads(meta.read_text());assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256'];continue
        ready=(RUN/'dense'/digest_text(v['video_id'])).with_suffix('.json')
        while not ready.exists():
            pid=json.loads((RUN/'jobs.json').read_text())['dense_pid']
            try:os.kill(pid,0)
            except ProcessLookupError:raise RuntimeError('Dense preparation ended with a missing record')
            time.sleep(2)
        images,r=read_images(v);dense=make_record(encoder,frequency,images,r,device)
        sparse=[]
        for s in samples[v['video_id']]:
            path=ROOT/s['crop_path'];assert digest(path)==s['crop_sha256']
            with Image.open(path) as im:sparse.append(storage_pixels(np.asarray(im.convert('RGB')).copy()))
        old=json.loads((ROOT/'runs/improve_v4/features'/digest_text(v['video_id'])).with_suffix('.json').read_text())
        assert len(sparse)==old['sample_count']
        sparse_features,sparse_spatial,_=encode_images(encoder,None,sparse,device)
        s={'features':sparse_features,'spatial':sparse_spatial}
        arrays={**{'dense_'+k:val for k,val in dense.items()},**{'sparse_'+k:val for k,val in s.items()}}
        tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);tmp.replace(p.with_suffix('.npz'))
        write_json(meta,{'video':v,'dense_windows':r['windows'],'dense_frames':r['frames'],'attempted':r['attempted'],
            'sparse_windows':old['windows'],'sparse_frames':old['frames'],'arrays_sha256':digest(p.with_suffix('.npz'))})
        if index%50==0:status('encoding_dense_and_sparse',completed=index,expected=len(m['videos']))
    write_json(out/'complete.json',{'videos':len(m['videos']),'config_sha256':digest(out/'config.json')})


if __name__=='__main__':main()
