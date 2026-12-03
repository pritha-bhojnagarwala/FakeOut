"""New multi-face, timestamp-aware measurements; old runtime remains unchanged."""
from collections import Counter, defaultdict
import time
import cv2
import mediapipe as mp
import numpy as np
from .motion import GEOMETRY, LANDMARKER, boundary_flow, window_features, statistics
from .motion_measurements import measure
from .motion_shared import sequence
from .robust_tracking import TimeTracker, continuous_windows
from .video_utils import iter_sampled_frames, create_yunet_detector, detect_faces_yunet, clip_face_box


def overlap(a,b):
    low=np.maximum(a[:2],b[:2]);high=np.minimum(np.asarray(a[:2])+a[2:],np.asarray(b[:2])+b[2:])
    intersection=float(np.prod(np.maximum(high-low,0)))
    return intersection/max(a[2]*a[3]+b[2]*b[3]-intersection,1)


def face_box(points):
    low,high=points[:,:2].min(0),points[:,:2].max(0)
    return tuple(np.r_[low,high-low])


def extract(video):
    begun=time.monotonic();cv2.setNumThreads(1)
    opts=dict(base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER)),
              output_facial_transformation_matrixes=True)
    tracker=TimeTracker();tracks=defaultdict(list);mouths=defaultdict(list);counts=Counter()
    previous_gray=None;previous_time=None;detector=create_yunet_detector(score_threshold=.85);roi_boxes=[]
    with (mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
        **opts,running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=3)) as landmark,
        mp.tasks.vision.FaceLandmarker.create_from_options(mp.tasks.vision.FaceLandmarkerOptions(
        **opts,running_mode=mp.tasks.vision.RunningMode.IMAGE,num_faces=1)) as roi_landmark):
        for number,(index,timestamp,frame) in enumerate(iter_sampled_frames(video,.04)):
            counts['sampled_frames']+=1
            h,w=frame.shape[:2];scale=min(1.,960/max(h,w));image=cv2.resize(frame,(round(w*scale),round(h*scale)))
            h,w=image.shape[:2];gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            result=landmark.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),round(timestamp*1000))
            faces=[np.array([[p.x*w,p.y*h,p.z*w] for p in face]) for face in result.face_landmarks]
            rotations=[np.asarray(m)[:3,:3] for m in result.facial_transformation_matrixes]
            # ROI proposals recover small faces periodically, without inventing missing frames.
            if number%10==0:
                roi_boxes=[d['bbox_xywh'] for d in detect_faces_yunet(image,detector,960)[:3]]
            for proposed in roi_boxes:
                    box=clip_face_box(image,proposed)
                    if box is None or min(box[2:])<32 or any(overlap(box,face_box(p))>.3 for p in faces):continue
                    x,y,bw,bh=box;pad=.25*max(bw,bh)
                    crop_box=clip_face_box(image,(x-pad,y-pad,bw+2*pad,bh+2*pad))
                    x,y,bw,bh=crop_box;roi=cv2.resize(image[y:y+bh,x:x+bw],(256,256))
                    recovered=roi_landmark.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(roi,cv2.COLOR_BGR2RGB)))
                    if recovered.face_landmarks:
                        faces.append(np.array([[p.x*bw+x,p.y*bh+y,p.z*bw] for p in recovered.face_landmarks[0]]))
                        rotations.append(np.asarray(recovered.facial_transformation_matrixes[0])[:3,:3]);counts['roi_recoveries']+=1
            if not faces:counts['frames_without_landmarks']+=1
            if len(faces)>1:counts['multiple_face_frames']+=1
            ids=tracker.update([face_box(p) for p in faces],timestamp)
            do_flow=previous_time is None or timestamp-previous_time>=.1-1e-6
            for face,rotation,key in zip(faces,rotations,ids,strict=True):
                box=face_box(face);lw=np.linalg.norm(face[33,:2]-face[133,:2]);rw=np.linalg.norm(face[362,:2]-face[263,:2])
                if min(box[2:])<32 or max(lw,rw)<4:counts['face_resolution_rejections']+=1;continue
                clipped=clip_face_box(image,box)
                if clipped is None:counts['outside_rejections']+=1;continue
                x,y,bw,bh=clipped;patch=gray[y:y+bh,x:x+bw]
                outside=float(np.mean((face[:,0]<0)|(face[:,0]>=w)|(face[:,1]<0)|(face[:,1]>=h)))
                blur=float(cv2.Laplacian(patch,cv2.CV_32F).var())
                if outside>.1 or blur<4:counts['visibility_rejections']+=1;continue
                center=(face[33]+face[263])/2;distance=max(np.linalg.norm(face[33]-face[263]),1e-6)
                geometry=(((face-center)@rotation)/distance)[GEOMETRY,:2]
                flow=None
                if do_flow and previous_gray is not None:
                    small=cv2.resize(gray,(w//2,h//2));scaled=face.copy();scaled[:,:2]*=.5
                    values=boundary_flow(previous_gray,small,scaled)
                    if values is not None:flow=(np.asarray(values)/max(timestamp-previous_time,1e-6)).tolist()
                row={'time':timestamp,'frame_index':index,'measurements':measure(face),
                    'pose':cv2.Rodrigues(rotation)[0].flatten().tolist(),'area':box[2]*box[3],
                    'geometry':geometry.tolist(),'boundary':flow,
                    'visibility':[outside,float(lw/max(rw,1e-6)),blur,float(patch.std()),float(patch.mean())],
                    'eye_usable':min(lw,rw)>=4 and min(lw,rw)/max(lw,rw)>=.25}
                tracks[key].append(row)
                direction=face[263,:2]-face[33,:2];d=max(np.linalg.norm(direction),1.);c,s=direction/d
                matrix=np.array([[c,s],[-s,c]])*(64/d);mouth=(face[61,:2]+face[291,:2])/2
                affine=np.c_[matrix,np.array([48.,48.])-matrix@mouth]
                crop=cv2.warpAffine(gray,affine.astype('float32'),(96,96),borderMode=cv2.BORDER_REFLECT_101)
                mouths[key].append((timestamp,crop))
            if do_flow:previous_gray=cv2.resize(gray,(w//2,h//2));previous_time=timestamp
    windows=[];mouth_clips=[]
    primary=max(tracks,key=lambda k:sum(r['area'] for r in tracks[k]),default=None)
    for key,rows in tracks.items():
        for group in continuous_windows(rows):
            features=window_features(group,None)
            if np.mean([r['eye_usable'] for r in group])<.9:
                features.pop('blinking',None);features.pop('gaze',None);counts['eye_window_rejections']+=1
            flows=[r['boundary'] for r in group if r['boundary'] is not None]
            if len(flows)>=10:features['boundary']=statistics(flows).tolist()
            else:features.pop('boundary',None)
            start,end=group[0]['time'],group[-1]['time']
            windows.append({'track_id':key,'primary_track':key==primary,'start_seconds':start,'end_seconds':end,
                'samples':len(group),'features':features,'sequence':sequence(group).tolist()})
            candidates=[crop for t,crop in mouths[key] if start<=t<=end]
            rate=(len(group)-1)/(end-start)
            if len(candidates)>=29 and rate>=23:
                offset=(len(candidates)-29)//2;mouth_clips.append(np.stack(candidates[offset:offset+29]))
            else:mouth_clips.append(np.empty((0,96,96),dtype='uint8'));counts['mouth_rate_or_length_rejections']+=1
    counts['tracks']=len(tracks);counts['usable_windows']=len(windows)
    if not windows:counts['no_continuous_window']=1
    return {'format':'motion_measurements_v2','windows':windows,'mouths':mouth_clips,
        'diagnostics':dict(counts),'elapsed_seconds':time.monotonic()-begun,
        'limitation':'Multiple tracks have clip labels, not per-person manipulation annotations. Fake fitting uses the dominant track only.'}
