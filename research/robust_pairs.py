"""Source-related natural pairs and self-blending-inspired training examples."""
from collections import defaultdict,Counter
import io
import random
import cv2
import numpy as np
from PIL import Image,ImageFilter
import torch
from torch.utils.data import Dataset
from .full_ffpp import digest
from .spatial_data import image_transform


def make_pairs(manifest):
    videos={v['video_id']:v for v in manifest['videos'] if v['split']=='train'}
    samples=defaultdict(list)
    for s in manifest['samples']:
        if s['video_id'] in videos:samples[s['video_id']].append(s)
    for values in samples.values():values.sort(key=lambda s:s['timestamp_seconds_estimated'])
    real=defaultdict(list)
    for v in videos.values():
        if v['label']==0:
            for source in v['source_ids']:real[(v['domain'],v['compression'],source)].append(v)
    pairs=[];excluded=Counter()
    for v in videos.values():
        if not v['label']:continue
        candidates={r['video_id']:r for source in v['source_ids'] for r in real[(v['domain'],v['compression'],source)]}
        assert all(r['split']==v['split'] and r['group_id']==v['group_id'] for r in candidates.values())
        for fake in samples[v['video_id']]:
            options=[]
            for r in candidates.values():
                for s in samples[r['video_id']]:
                    delta=abs(s['timestamp_seconds_estimated']-fake['timestamp_seconds_estimated'])
                    if delta<=.55:options.append((delta,r['video_id'],s))
            if not options:excluded['no_matching_source_timestamp']+=1;continue
            # Both possible originals are related sources; no unverified donor/target claim.
            options.sort(key=lambda x:(x[0],x[1]))
            pairs.append({'real':options[0][2],'fake':fake,'owner':v,'synthetic':False,
                'related_original_candidates':sorted(candidates)})
    genuine=[s for key,values in samples.items() if videos[key]['label']==0 for s in values]
    return pairs,genuine,videos,dict(excluded)


def blend(image,rng):
    """A documented SBI-inspired variant, not the paper's exact implementation."""
    pixels=np.asarray(image,dtype='float32');side=pixels.shape[0]
    matrix=cv2.getRotationMatrix2D((side/2,side/2),rng.uniform(-4,4),rng.uniform(.96,1.04))
    matrix[:,2]+=[rng.uniform(-3,3),rng.uniform(-3,3)]
    source=cv2.warpAffine(pixels,matrix,(side,side),borderMode=cv2.BORDER_REFLECT_101)
    source=np.clip(source*np.array([rng.uniform(.9,1.1) for _ in range(3)])+rng.uniform(-8,8),0,255)
    if rng.random()<.5:source=cv2.GaussianBlur(source,(3,3),rng.uniform(.2,1.))
    mask=np.zeros((side,side),dtype='float32')
    center=(int(side*rng.uniform(.44,.56)),int(side*rng.uniform(.44,.58)))
    axes=(int(side*rng.uniform(.23,.36)),int(side*rng.uniform(.29,.43)))
    cv2.ellipse(mask,center,axes,rng.uniform(-15,15),0,360,1,-1)
    sigma=rng.uniform(2,10);mask=cv2.GaussianBlur(mask,(0,0),sigma)[...,None]*rng.uniform(.65,1.)
    return Image.fromarray(np.clip(pixels*(1-mask)+source*mask,0,255).astype('uint8'))


def shared_processing(images,rng):
    flip=rng.random()<.5;size=rng.randint(112,224);jpeg=rng.randint(40,100)
    blur=rng.uniform(.1,.8) if rng.random()<.25 else None
    brightness=rng.uniform(.92,1.08)
    output=[]
    for image in images:
        if flip:image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        image=Image.fromarray(np.clip(np.asarray(image,dtype='float32')*brightness,0,255).astype('uint8'))
        image=image.resize((size,size),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.BILINEAR)
        if blur is not None:image=image.filter(ImageFilter.GaussianBlur(blur))
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=jpeg);stream.seek(0)
        with Image.open(stream) as decoded:output.append(decoded.convert('RGB'))
    return output


class PairedCrops(Dataset):
    def __init__(self,natural,genuine,videos,include_blends,epoch):
        rng=random.Random(20261127+epoch);self.rows=[];self.transform=image_transform();self.epoch=epoch
        groups=defaultdict(list)
        for row in natural:groups[row['owner']['video_id']].append(row)
        for values in groups.values():self.rows.extend(rng.sample(values,min(4,len(values))))
        if include_blends:
            groups=defaultdict(list)
            for s in genuine:groups[s['video_id']].append(s)
            for key,values in groups.items():
                for s in rng.sample(values,min(2,len(values))):
                    self.rows.append({'real':s,'fake':s,'synthetic':True,'owner':videos[key]})
        def category(row):
            v=row['owner'];return ('synthetic',v['domain'],'blend') if row['synthetic'] else ('natural',v['domain'],v['manipulation_type'])
        counts=Counter(category(r) for r in self.rows)
        families={c[0] for c in counts};domains={f:{c[1] for c in counts if c[0]==f} for f in families}
        methods=Counter((c[0],c[1]) for c in counts)
        video_counts=Counter((category(r),r['owner']['video_id']) for r in self.rows)
        category_videos=Counter(c for c,key in video_counts)
        for row in self.rows:
            c=category(row);row['weight']=len(self.rows)/len(families)/len(domains[c[0]])/methods[c[:2]]/category_videos[c]/video_counts[(c,row['owner']['video_id'])]
        rng.shuffle(self.rows)

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index];images=[]
        for s in (row['real'],row['fake']):
            assert digest(s['crop_path'])==s['crop_sha256']
            with Image.open(s['crop_path']) as source:images.append(source.convert('RGB'))
        rng=random.Random(self.epoch*1000003+index)
        if row['synthetic']:images[1]=blend(images[0],rng)
        images=shared_processing(images,rng)
        return torch.stack([self.transform(image) for image in images]),float(row['weight'])
