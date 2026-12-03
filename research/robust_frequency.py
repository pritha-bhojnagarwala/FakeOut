"""Local frequency patches and short-window classification, version 2."""
from functools import lru_cache
import numpy as np
import cv2
from .train_frequency import dct_features
from .video_utils import create_yunet_detector,detect_faces_yunet,clip_face_box,iter_sampled_frames


@lru_cache(maxsize=2)
def masks(side):
    axis=np.fft.fftshift(np.fft.fftfreq(side));x,y=np.meshgrid(axis,axis)
    radius=np.hypot(x,y);angle=np.mod(np.arctan2(y,x),np.pi)
    bins=[(radius>=a)&(radius<b)&(angle>=j*np.pi/8)&(angle<(j+1)*np.pi/8)
          for a,b in zip((.02,.06,.12,.22,.35),(.06,.12,.22,.35,.71)) for j in range(8)]
    return bins,np.outer(np.hanning(side),np.hanning(side)).astype('float32')


def region_features(image):
    bins,window=masks(image.shape[0]);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype('float32')
    spectrum=np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((gray-gray.mean())*window,norm='ortho'))))
    fft=np.asarray([(spectrum[b].mean(),spectrum[b].std()) for b in bins]).ravel()
    return np.r_[dct_features(image),fft].astype('float32')


def local_features(face):
    global_features=region_features(face)
    patches=np.stack([region_features(face[y:y+112,x:x+112]) for y in (0,112) for x in (0,112)])
    return np.r_[global_features,patches.mean(0),patches.max(0),patches.std(0)].astype('float32')


def extract(video):
    cv2.setNumThreads(1);detector=create_yunet_detector(score_threshold=.85)
    vectors=[];times=[]
    for _,t,frame in iter_sampled_frames(video,.5):
        boxes=[clip_face_box(frame,d['bbox_xywh']) for d in detect_faces_yunet(frame,detector,640)]
        box=max((b for b in boxes if b is not None),key=lambda b:b[2]*b[3],default=None)
        if box:
            x,y,w,h=box;vectors.append(local_features(cv2.resize(frame[y:y+h,x:x+w],(224,224))));times.append(t)
    windows=[];features=[]
    if times:
        for start in np.arange(0,times[-1]+1e-6,1.5):
            ids=np.flatnonzero((np.asarray(times)>=start)&(np.asarray(times)<start+3))
            if len(ids)<3 or times[ids[-1]]-times[ids[0]]<.9:continue
            values=np.asarray(vectors)[ids]
            features.append(np.r_[values.mean(0),values[:,:206].std(0)].astype('float32'))
            windows.append({'start_seconds':times[ids[0]],'end_seconds':times[ids[-1]],'samples':len(ids)})
    return np.asarray(features,dtype='float32').reshape(-1,1030),windows


def pool_scores(owners,scores,method):
    from collections import defaultdict
    grouped=defaultdict(list);videos={}
    for v,s in zip(owners,scores,strict=True):grouped[v['video_id']].append(float(s));videos[v['video_id']]=v
    output=[]
    for key,values in grouped.items():
        values=np.sort(values)
        if method=='upper_quartile':values=values[-max(1,int(np.ceil(len(values)/4))):]
        output.append({**videos[key],'score':float(np.mean(values))})
    return output
