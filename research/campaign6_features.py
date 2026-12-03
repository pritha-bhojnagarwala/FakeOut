"""Bounded CLIP, fresh spatial and local residual evidence on screened groups."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'runs/experiments_v6/cache/matplotlib'))
import cv2
import numpy as np
from PIL import Image
import torch
import open_clip
from .campaign6_common import ROOT,RUN,manifest,read,key,status,limited
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .experiment5_dense import read_images
from .experiment5_features import encode_images,storage_pixels
from .spatial import load_checkpoint

def residual_maps(rgb):
    """Four local regions, no DCT/FFT: signed noise and fixed derivative maps."""
    x=cv2.resize(rgb,(224,224)).astype('float32')/255.
    gray=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY);noise=gray-cv2.GaussianBlur(gray,(0,0),1.)
    maps=np.stack([noise,cv2.Laplacian(gray,cv2.CV_32F),
        (x[:,:,0]-x[:,:,1])-cv2.GaussianBlur(x[:,:,0]-x[:,:,1],(0,0),1.),
        (x[:,:,2]-x[:,:,1])-cv2.GaussianBlur(x[:,:,2]-x[:,:,1],(0,0),1.)])
    patches=[]
    for y in (0,112):
        for z in (0,112):
            a=maps[:,y:y+112,z:z+112];a=np.stack([cv2.resize(v,(32,32),interpolation=cv2.INTER_AREA) for v in a])
            a=np.clip(a*16,-3,3);patches.append(a)
    return np.asarray(patches,dtype='float32')

def clip_model(device):
    model,_,transform=open_clip.create_model_and_transforms('ViT-B-32',pretrained=str(RUN/'assets/open_clip_model.safetensors'),device=device)
    visual=model.visual.eval();del model
    for p in visual.parameters():p.requires_grad_(False)
    return visual,transform

def clip_encode(model,transform,images,device):
    outputs=[]
    with torch.inference_mode():
        for start in range(0,len(images),24):
            x=torch.stack([transform(Image.fromarray(p)) for p in images[start:start+24]]).to(device)
            f=model(x);f=torch.nn.functional.normalize(f,dim=-1);outputs.extend(f.cpu().numpy())
    return np.asarray(outputs,dtype='float32').reshape(-1,512)

def load_records():
    result=[]
    for v in manifest()['videos']:
        if v['partition']=='excluded_identity':continue
        p=RUN/'features'/key(v['video_id']);meta=read(p.with_suffix('.json'))
        assert meta['video']==v and digest(p.with_suffix('.npz'))==meta['arrays_sha256']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as arrays:meta['arrays']={k:arrays[k] for k in arrays.files}
        result.append(meta)
    return result

def main():
    out=RUN/'features';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    chosen=read(RUN/'spatial/selection.json');encoder_path=ROOT/chosen['path']
    lock_config(out/'config.json',{'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),
        'encoder_sha256':digest(encoder_path),'clip_sha256':digest(RUN/'assets/open_clip_model.safetensors'),
        'dense_source_sha256':digest(ROOT/'runs/experiments_v5/dense/config.json'),
        'counts':'two fixed sparse frames/train video; four/development video; two dense 8-Hz regions'})
    torch.set_num_threads(2);cv2.setNumThreads(1);device=torch.device('mps');assert torch.backends.mps.is_available()
    clip,transform=clip_model(device);encoder,_=load_checkpoint(encoder_path,device)
    m=manifest();samples=defaultdict(list)
    for s in m['samples']:samples[s['video_id']].append(s)
    videos=[v for v in m['videos'] if v['partition']!='excluded_identity'];remaining=[]
    for v in videos:
        p=out/key(v['video_id'])
        if not p.with_suffix('.json').exists():remaining.append(v);continue
        r=read(p.with_suffix('.json'));assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256']
    def prepare(v):
        images=[]
        for s in limited(samples[v['video_id']],2 if v['partition']=='train' else 4):
            assert digest(s['crop_path'])==s['crop_sha256']
            with Image.open(s['crop_path']) as im:images.append(storage_pixels(np.asarray(im.convert('RGB'))))
        maps=np.asarray([residual_maps(p) for p in images],dtype='float16').reshape(-1,4,4,32,32)
        # Cached dense pixels contain no learned features. Load with the original metadata.
        legacy={k:val for k,val in v.items() if k not in ('legacy_partition','identity_component','identity_screened')};legacy['partition']=v['legacy_partition']
        pixels,dense=read_images(legacy)
        return v,images,maps,pixels,dense
    # Small blocks batch different videos together without an unbounded image queue.
    completed=len(videos)-len(remaining)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(remaining),16):
            block=list(pool.map(prepare,remaining[start:start+16]));all_sparse=[p for v,images,maps,pixels,dense in block for p in images];all_dense=[p for v,images,maps,pixels,dense in block for p in pixels]
            clip_features=clip_encode(clip,transform,all_sparse,device) if all_sparse else np.empty((0,512),dtype='float32')
            features,spatial,_=encode_images(encoder,None,all_dense,device);sparse_offset=0;dense_offset=0
            for v,images,maps,pixels,dense in block:
                p=out/key(v['video_id']);si=slice(sparse_offset,sparse_offset+len(images));di=slice(dense_offset,dense_offset+len(pixels))
                temporary=p.with_suffix('.tmp.npz');np.savez_compressed(temporary,clip=clip_features[si],residual=maps,dense_features=features[di],dense_spatial=spatial[di]);temporary.replace(p.with_suffix('.npz'))
                write_json(p.with_suffix('.json'),{'video':v,'windows':dense['windows'],'frames':dense['frames'],
                    'sparse_samples':len(images),'arrays_sha256':digest(p.with_suffix('.npz'))})
                sparse_offset+=len(images);dense_offset+=len(pixels)
            completed+=len(block);status('new_feature_encoding',completed=completed,expected=len(videos))
    write_json(out/'complete.json',{'videos':len(videos),'config_sha256':digest(out/'config.json')})

if __name__=='__main__':main()
