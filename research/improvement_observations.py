"""Exact one-Hz crop observations for frozen candidate replay and runtime checks."""
from collections import defaultdict
import cv2
import numpy as np
from .face_tracking import FaceTracker
from .video_utils import create_yunet_detector,detect_faces_yunet,clip_face_box,iter_sampled_frames,crop_face,preprocess_face
from .improvement_features import spectrum,crop_quality


def extract(video):
    cv2.setNumThreads(1);detector=create_yunet_detector(score_threshold=.85);tracker=FaceTracker()
    images=[];frames=[];confidence=[];segments=defaultdict(list);previous={};sampled=0
    for step,(index,t,frame) in enumerate(iter_sampled_frames(video,1.)):
        sampled+=1;detections=detect_faces_yunet(frame,detector,640)
        boxes=[(i,clip_face_box(frame,d['bbox_xywh'])) for i,d in enumerate(detections)];boxes=[(i,b) for i,b in boxes if b is not None]
        tracks=dict(zip((i for i,b in boxes),tracker.update([b for i,b in boxes]),strict=True))
        primary=max(boxes,key=lambda r:r[1][2]*r[1][3],default=None)
        if primary is None:continue
        i,box=primary;track=tracks[i];value=len(images)
        pixels=(preprocess_face(crop_face(frame,box))*255).round().clip(0,255).astype('uint8')
        images.append(pixels);confidence.append(detections[i]['confidence']);frames.append({'frame_index':index,'timestamp_seconds_estimated':t})
        if previous.get(track)!=step-1:segments[track].append([])
        segments[track][-1].append(value);previous[track]=step
    windows=[part[i:i+8] for parts in segments.values() for part in parts for i in range(0,len(part),8) if len(part[i:i+8])>=3]
    return assemble(images,confidence,sampled,windows,frames)


def assemble(images,confidence,sampled,windows,frames):
    ids=np.unique(np.linspace(0,max(0,len(images)-1),min(8,len(images))).astype(int))
    quality=np.r_[np.mean([crop_quality(p) for p in images],axis=0) if images else np.zeros(4),
                  np.mean(confidence) if confidence else 0,len(images)/max(1,sampled)].astype('float32')
    return {'pixels':np.asarray(images,dtype='uint8').reshape(-1,224,224,3),'windows':windows,'frames':frames,
            'spectra':np.asarray([spectrum(images[i]) for i in ids],dtype='float16').reshape(-1,3,32,32),
            'spectral_ids':ids,'quality':quality}
