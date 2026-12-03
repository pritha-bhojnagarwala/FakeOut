"""Shared frozen-encoder features for one-Hz tracks and short four-Hz bursts."""
from collections import defaultdict
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from .face_tracking import FaceTracker
from .full_ffpp import digest
from .spatial_data import image_transform
from .train_temporal import tracked_windows
from .video_utils import get_video_info,iter_sampled_frames,create_yunet_detector,detect_faces_yunet,clip_face_box,crop_face,preprocess_face
from .recovery_common import ROOT


def burst_indices(sample_count):
    if sample_count<=0:return []
    count=min(3,max(1,sample_count//8))
    return [list(range(int(s),min(sample_count,int(s)+8))) for s in np.unique(np.rint(np.linspace(0,max(0,sample_count-8),count)).astype(int))]


def raw_images(video,schedules=('one_hz','four_hz_bursts')):
    info=get_video_info(video);transform=image_transform();images=[];frames=[]
    trackers={name:FaceTracker() for name in schedules}
    previous={name:{} for name in schedules};segments={name:defaultdict(list) for name in schedules}
    native_ok=info['fps']>=4
    bursts=burst_indices(math.ceil(info['duration']*4)) if native_ok else []
    dense_lookup={step:i for i,ids in enumerate(bursts) for step in ids}
    dense_burst=None;steps={name:0 for name in schedules};one_sample=0
    detector=create_yunet_detector(score_threshold=.85);cv2.setNumThreads(1)
    for step,(index,t,frame) in enumerate(iter_sampled_frames(video,.25)):
        active=[]
        if 'one_hz' in schedules and t>=one_sample:
            active.append('one_hz');one_sample+=1
        if 'four_hz_bursts' in schedules and step in dense_lookup:
            if dense_burst!=dense_lookup[step]:
                # Never join samples across unobserved gaps between bursts.
                trackers['four_hz_bursts']=FaceTracker();previous['four_hz_bursts']={}
                dense_burst=dense_lookup[step]
            active.append('four_hz_bursts')
        if not active:continue
        faces=detect_faces_yunet(frame,detector,640)
        boxes=[(i,clip_face_box(frame,f['bbox_xywh'])) for i,f in enumerate(faces)];boxes=[(i,b) for i,b in boxes if b is not None]
        primary=max(boxes,key=lambda r:r[1][2]*r[1][3],default=None)
        feature_index=None
        if primary:
            pixels=(preprocess_face(crop_face(frame,primary[1]))*255).round().clip(0,255).astype('uint8')
            feature_index=len(images);images.append(transform(Image.fromarray(pixels)))
            frames.append({'source_frame_index':index,'timestamp_seconds':t})
        for name in active:
            ids=dict(zip((i for i,b in boxes),trackers[name].update([b for i,b in boxes]),strict=True))
            if primary:
                key=(dense_burst,ids[primary[0]]) if name=='four_hz_bursts' else ids[primary[0]]
                if previous[name].get(key)!=steps[name]-1:segments[name][key].append([])
                segments[name][key][-1].append(feature_index);previous[name][key]=steps[name]
            steps[name]+=1
    windows={name:[part[i:i+8] for values in segments[name].values() for part in values for i in range(0,len(part),8) if len(part[i:i+8])>=3] for name in schedules}
    return images,frames,windows,{'fps':info['fps'],'dense_native_rate_eligible':native_ok,'burst_sample_indices':bursts}


def training_images(video,samples):
    """Reuse original one-Hz PNGs; dense images are decoded without saving PNGs."""
    transform=image_transform();images=[];frames=[]
    for s in samples:
        assert digest(s['crop_path'])==s['crop_sha256']
        with Image.open(s['crop_path']) as image:images.append(transform(image.convert('RGB')))
        frames.append({'source_frame_index':s['frame_index'],'timestamp_seconds':s['timestamp_seconds_estimated']})
    one,_=tracked_windows(ROOT,[video],samples)
    dense,df,dw,info=raw_images(video['video_path'],('four_hz_bursts',))
    offset=len(images);images.extend(dense);frames.extend(df)
    return images,frames,{'one_hz':one,'four_hz_bursts':[[i+offset for i in w] for w in dw['four_hz_bursts']]},info


def encode(model,images,device):
    if not images:return np.empty((0,512),dtype='float32')
    values=[]
    with torch.inference_mode():
        for start in range(0,len(images),32):values.append(model.encode(torch.stack(images[start:start+32]).to(device)).cpu().numpy())
    result=np.concatenate(values).astype('float32');assert np.isfinite(result).all()
    return result
