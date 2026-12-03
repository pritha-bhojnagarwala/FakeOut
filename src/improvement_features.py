"""One crop pass: fixed CNN embeddings, spectral maps and quality evidence."""
from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader,Dataset
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN,ENCODER,initialize,status
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .train_full_spatial import capped_indices
from .train_temporal import tracked_windows


def spectrum(pixels):
    gray=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY).astype('float32')/255.
    gray=cv2.resize(gray,(224,224),interpolation=cv2.INTER_AREA)
    fft=np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray)))).astype('float32');fft[110:114,110:114]=0
    dct=np.log1p(np.abs(cv2.dct(gray)));dct[:2,:2]=0
    residual=gray-cv2.GaussianBlur(gray,(0,0),1.)
    maps=[]
    for image in (fft,dct,residual):
        image=cv2.resize(image,(32,32),interpolation=cv2.INTER_AREA)
        maps.append(np.clip((image-image.mean())/max(float(image.std()),1e-5),-5,5))
    return np.asarray(maps,dtype='float32')


def crop_quality(pixels):
    gray=cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
    return [float(np.log1p(cv2.Laplacian(gray,cv2.CV_32F).var())/12),float(gray.mean()/255),
            float(gray.std()/128),float(((gray<8)|(gray>247)).mean())]


class Inputs(Dataset):
    def __init__(self,samples,selected):self.samples=samples;self.selected=selected;self.transform=image_transform()
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i];p=Path(s['crop_path']).resolve()
        assert p.is_relative_to(ROOT) and digest(p)==s['crop_sha256']
        with Image.open(p) as image:pixels=np.asarray(image.convert('RGB'))
        return self.transform(Image.fromarray(pixels)),spectrum(pixels) if i in self.selected else np.zeros((3,32,32),dtype='float32'),np.asarray(crop_quality(pixels),dtype='float32'),i


def main():
    m=initialize();out=RUN/'features';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    torch.set_num_threads(2);cv2.setNumThreads(1);assert torch.backends.mps.is_available();device=torch.device('mps')
    encoder,_=load_checkpoint(ENCODER,device)
    config={'manifest_sha256':digest(RUN/'manifest.json'),'encoder_sha256':digest(ENCODER),
            'source_sha256':digest(__file__),'spectral_maps':'32x32 log FFT, log DCT, high-pass residual; per-map standardized',
            'sampling':'Existing verified one-second primary-face crops; no source-video decode or frame interpolation.'}
    from .robust_common import lock_config
    lock_config(out/'config.json',config)
    grouped=defaultdict(list)
    for s in m['samples']:grouped[s['video_id']].append(s)
    videos={v['video_id']:v for v in m['videos']}
    remaining=[v for v in m['videos'] if not (out/(digest_text(v['video_id'])+'.json')).exists()]
    # One bounded block keeps recoverable progress and modest unified-memory use.
    for block in range(0,len(remaining),128):
        batch_videos=remaining[block:block+128];samples=[s for v in batch_videos for s in grouped[v['video_id']]]
        if not samples:
            for v in batch_videos:
                p=out/digest_text(v['video_id']);np.savez_compressed(p.with_suffix('.npz'),features=np.empty((0,512),dtype='float32'),spectra=np.empty((0,3,32,32),dtype='float16'),spectral_ids=np.empty(0,dtype='int64'),quality=np.zeros(6,dtype='float32'))
                write_json(p.with_suffix('.json'),{'video':v,'windows':[],'sample_count':0,'arrays_sha256':digest(p.with_suffix('.npz'))})
            continue
        selected=set(capped_indices(samples,8));features=np.empty((len(samples),512),dtype='float32');maps={};quality={}
        loader=DataLoader(Inputs(samples,selected),batch_size=64,num_workers=2,shuffle=False,persistent_workers=False)
        with torch.inference_mode():
            for images,spectra,q,ids in loader:
                emb=encoder.encode(images.to(device)).cpu().numpy();features[ids.numpy()]=emb
                for i,vector,quality_row in zip(ids.tolist(),spectra.numpy(),q.numpy(),strict=True):
                    quality[i]=quality_row
                    if i in selected:maps[i]=vector
        indices=defaultdict(list)
        for i,s in enumerate(samples):indices[s['video_id']].append(i)
        for v in batch_videos:
            ids=indices[v['video_id']];own=[samples[i] for i in ids];windows,_=tracked_windows(ROOT,[v],own)
            chosen=[i for i in ids if i in selected];local={j:i for i,j in enumerate(ids)}
            q=np.mean([quality[i] for i in ids],axis=0) if ids else np.zeros(4)
            q=np.r_[q,np.mean([samples[i].get('detection_confidence',0) for i in ids]) if ids else 0,len(ids)/max(1,v.get('sampled_frames',len(ids)))]
            p=out/digest_text(v['video_id']);temp=p.with_suffix('.tmp.npz')
            np.savez_compressed(temp,features=features[ids],spectra=np.asarray([maps[i] for i in chosen],dtype='float16').reshape(-1,3,32,32),
                spectral_ids=np.asarray([local[i] for i in chosen],dtype='int64'),quality=q.astype('float32'))
            temp.replace(p.with_suffix('.npz'))
            write_json(p.with_suffix('.json'),{'video':v,'windows':windows,'sample_count':len(ids),
                'frames':[{'frame_index':s['frame_index'],'timestamp_seconds_estimated':s['timestamp_seconds_estimated']} for s in own],
                'arrays_sha256':digest(p.with_suffix('.npz'))})
        complete=len(list(out.glob('*.npz')));status('encoding_crop_features',completed=complete,expected=len(m['videos']))
        print('Improvement features',complete,'/',len(m['videos']),flush=True)
    write_json(out/'complete.json',{'videos':len(m['videos']),'config_sha256':digest(out/'config.json')})
    print('COMPLETE shared CNN/spectral/quality features',flush=True)


if __name__=='__main__':main()
