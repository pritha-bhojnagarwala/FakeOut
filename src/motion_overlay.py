"""Visualization-only face anchors; never changes model inputs or predictions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .face_tracking import FaceTracker
from .full_ffpp import write_json
from .motion import LANDMARKER
from .motion_overlay_regions import expression_regions,boundary_regions,normalize_regions
from .video_utils import iter_sampled_frames


def anchors(face, width, height):
    """Normalized anatomical anchors, not a learned pixel attribution map."""
    def point(value):
        return [round(float(value[0]/width),6),round(float(value[1]/height),6)]
    low,high=face[:,:2].min(0),face[:,:2].max(0)
    return {'face':[*point(low),round(float((high[0]-low[0])/width),6),round(float((high[1]-low[1])/height),6)],
        'left_eye':point((face[33]+face[133])/2),
        'right_eye':point((face[362]+face[263])/2),
        'mouth':point((face[61]+face[291]+face[13]+face[14])/4),
        'eye_width':round(float((np.linalg.norm(face[33,:2]-face[133,:2])+np.linalg.norm(face[362,:2]-face[263,:2]))/2/width),6),
        'mouth_width':round(float(np.linalg.norm(face[61,:2]-face[291,:2])/width),6)}


def extract(video, mode='dense'):
    """Mirror the served extractor's sampling, tracking and primary-face gates.

    This pass exports geometry and descriptive regional motion. Scoring uses the frozen
    pipeline. A highlight locates the anatomy involved in a flagged check, not
    pixels proven to contain a forgery.
    """
    cv2.setNumThreads(1)
    interval=.1 if mode=='legacy' else .04
    options=mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1 if mode=='dense' else 2,
        output_facial_transformation_matrixes=True)
    tracker=FaceTracker();tracks=defaultdict(list);areas=defaultdict(float)
    previous_faces={};flow_gray=None;flow_time=None;flow_tracks=set();last_boundary={}
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for _,t,frame in iter_sampled_frames(video,interval):
            h,w=frame.shape[:2];scale=min(1.,640/max(h,w))
            image=cv2.resize(frame,(round(w*scale),round(h*scale)));h,w=image.shape[:2]
            detected=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),round(t*1000))
            faces=[np.asarray([[p.x*w,p.y*h,p.z*w] for p in f]) for f in detected.face_landmarks]
            boxes=[]
            for face in faces:
                low,high=face[:,:2].min(0),face[:,:2].max(0);boxes.append((*low,*(high-low)))
            ids=tracker.update(boxes);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            do_flow=flow_time is None or t-flow_time>=.1-1e-6
            accepted=set()
            for face,box,key in zip(faces,boxes,ids,strict=True):
                left=np.linalg.norm(face[33,:2]-face[133,:2]);right=np.linalg.norm(face[362,:2]-face[263,:2])
                if min(left,right)<6 or min(box[2:])<35:continue
                outside=np.mean((face[:,0]<0)|(face[:,0]>=w)|(face[:,1]<0)|(face[:,1]>=h))
                patch=gray[max(0,int(box[1])):min(h,int(box[1]+box[3])),max(0,int(box[0])):min(w,int(box[0]+box[2]))]
                if not patch.size:continue
                blur=float(cv2.Laplacian(patch,cv2.CV_32F).var())
                if mode!='legacy' and (outside>.05 or blur<10 or min(left,right)/max(left,right)<.35):continue
                areas[key]+=box[2]*box[3]
                sample={'time':round(t,6),**anchors(face,w,h)}
                prior=previous_faces.get(key)
                if prior is not None and 0<t-prior[0]<=.16:
                    sample['expression_regions']=expression_regions(prior[1],face,w,h,t-prior[0])
                previous_faces[key]=(t,face)
                if do_flow and flow_gray is not None and flow_gray.shape==gray.shape and key in flow_tracks and t-flow_time<=.2:
                    last_boundary[key]=(t,boundary_regions(flow_gray,gray,face,t-flow_time))
                recent=last_boundary.get(key)
                if recent and t-recent[0]<=.16:
                    # Follow the current contour while holding the latest 10 Hz measurement.
                    from .motion import CONTOUR
                    regions=[]
                    for r in recent[1]:
                        ids_arc=np.array_split(np.arange(len(CONTOUR)),6)[int(r['id'])]
                        ids_arc=np.r_[ids_arc,(ids_arc[-1]+1)%len(CONTOUR)]
                        regions.append({**r,'points':(face[np.asarray(CONTOUR)[ids_arc],:2]/[w,h]).round(6).tolist()})
                    sample['boundary_regions']=regions
                tracks[key].append(sample);accepted.add(key)
            if do_flow:flow_gray=gray;flow_time=t;flow_tracks=accepted
    primary=max(areas,key=areas.get,default=None)
    samples=tracks.get(primary,[])
    capabilities=normalize_regions(samples)
    return {'schema_version':2,'status':'ready' if samples else 'unavailable',
        'kind':'anatomical_motion_review_cues','samples':samples,
        'capabilities':capabilities,
        'maximum_interpolation_gap_seconds':.16 if mode!='legacy' else .22,
        'interpretation':'Boundary/expression colors describe relative regional movement within classifier-flagged windows. They do not establish which pixels caused the classifier score or prove manipulation.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    args=parser.parse_args()
    model=json.loads(args.model.read_text())
    mode=model.get('mode','legacy')
    if mode not in ('dense','dense_unsmoothed','legacy'):raise ValueError('Unsupported motion visualization mode')
    write_json(args.output,extract(args.video,mode))


if __name__=='__main__':main()
