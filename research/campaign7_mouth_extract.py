"""Mouth-only path matching robust_v2 observations, without unused flow measurements.

Face detection, tracking, quality gates, mouth affine and parent windows are unchanged.
Native parity is required against the existing stored development mouth clips.
"""
from collections import defaultdict
import cv2
import mediapipe as mp
import numpy as np
from .motion import LANDMARKER
from .robust_motion_extract import overlap,face_box
from .robust_tracking import TimeTracker,continuous_windows
from .video_utils import iter_sampled_frames,create_yunet_detector,detect_faces_yunet,clip_face_box


def extract(video):
    cv2.setNumThreads(1);opts=dict(base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),output_facial_transformation_matrixes=True)
    tracker=TimeTracker();tracks=defaultdict(list);mouths=defaultdict(list);detector=create_yunet_detector(score_threshold=.85);roi_boxes=[]
    with (mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(**opts,running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=3)) as landmark,
          mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(**opts,running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1)) as roi_landmark):
        for number,(index,timestamp,frame) in enumerate(iter_sampled_frames(video,.04)):
            h,w=frame.shape[:2];scale=min(1.,960/max(h,w));image=cv2.resize(frame,(round(w*scale),round(h*scale)));h,w=image.shape[:2];gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            result=landmark.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),round(timestamp*1000))
            faces=[np.array([[p.x*w,p.y*h,p.z*w] for p in face]) for face in result.face_landmarks]
            if number%10==0:roi_boxes=[d['bbox_xywh'] for d in detect_faces_yunet(image,detector,960)[:3]]
            for proposed in roi_boxes:
                box=clip_face_box(image,proposed)
                if box is None or min(box[2:])<32 or any(overlap(box,face_box(p))>.3 for p in faces):continue
                x,y,bw,bh=box;pad=.25*max(bw,bh);crop_box=clip_face_box(image,(x-pad,y-pad,bw+2*pad,bh+2*pad));x,y,bw,bh=crop_box;roi=cv2.resize(image[y:y+bh,x:x+bw],(256,256))
                recovered=roi_landmark.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)))
                if recovered.face_landmarks:faces.append(np.array([[p.x*bw+x,p.y*bh+y,p.z*bw] for p in recovered.face_landmarks[0]]))
            ids=tracker.update([face_box(p) for p in faces],timestamp)
            for face,key in zip(faces,ids,strict=True):
                box=face_box(face);lw=np.linalg.norm(face[33,:2]-face[133,:2]);rw=np.linalg.norm(face[362,:2]-face[263,:2])
                if min(box[2:])<32 or max(lw,rw)<4:continue
                clipped=clip_face_box(image,box)
                if clipped is None:continue
                x,y,bw,bh=clipped;patch=gray[y:y+bh,x:x+bw];outside=float(np.mean((face[:,0]<0)|(face[:,0]>=w)|(face[:,1]<0)|(face[:,1]>=h)));blur=float(cv2.Laplacian(patch,cv2.CV_32F).var())
                if outside>.1 or blur<4:continue
                tracks[key].append({'time':timestamp,'frame_index':index,'area':box[2]*box[3]})
                direction=face[263,:2]-face[33,:2];d=max(np.linalg.norm(direction),1.);c,s=direction/d;matrix=np.array([[c,s],[-s,c]])*(64/d);mouth=(face[61,:2]+face[291,:2])/2
                affine=np.c_[matrix,np.array([48.,48.])-matrix@mouth];crop=cv2.warpAffine(gray,affine.astype('float32'),(96,96),borderMode=cv2.BORDER_REFLECT_101);mouths[key].append((timestamp,crop))
    windows=[];clips=[];primary=max(tracks,key=lambda k:sum(r['area'] for r in tracks[k]),default=None)
    for key,rows in tracks.items():
        for group in continuous_windows(rows):
            start,end=group[0]['time'],group[-1]['time'];windows.append({'track_id':key,'primary_track':key==primary,'start_seconds':start,'end_seconds':end,'samples':len(group)})
            candidates=[crop for t,crop in mouths[key] if start<=t<=end];rate=(len(group)-1)/(end-start)
            if len(candidates)>=29 and rate>=23:offset=(len(candidates)-29)//2;clips.append(np.stack(candidates[offset:offset+29]))
            else:clips.append(np.empty((0,96,96),dtype='uint8'))
    return {'windows':windows,'mouths':clips}
