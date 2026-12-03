"""Bounded dense clips, with real observations and source-local face tracking."""
import argparse,io,json,math,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .experiment5_common import ROOT,RUN,initialize
from .face_tracking import FaceTracker
from .video_utils import create_yunet_detector,detect_faces_yunet,clip_face_box,crop_face,preprocess_face,get_video_info
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .robust_common import lock_config


def starts(duration,offset=0.):
    return sorted(set(round(min(max(0.,duration-2.),max(0.,duration*f-1.+offset)),6) for f in (1/3,2/3)))


def extract(video,offset=0.,regions=None):
    """JPEG storage round-trip is shared by training and live inference."""
    cv2.setNumThreads(1);info=get_video_info(video);fps=info['fps'];cap=cv2.VideoCapture(str(video))
    detector=create_yunet_detector(score_threshold=.85);images=[];frames=[];windows=[];attempted=0
    begin=starts(info['duration'],offset) if regions is None else sorted(set(min(max(0.,info['duration']-2.),max(0.,float(t)-1.+offset)) for t in regions[:2]))
    try:
        for clip,start in enumerate(begin):
            targets=sorted(set(int(math.ceil((start+i/8)*fps-1e-6)) for i in range(16)))
            targets=[i for i in targets if i<info['frame_count']]
            if not targets:continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,targets[0]);current=targets[0];tracker=FaceTracker();segments=[];segment=[];last_track=None;last_step=None
            for step,target in enumerate(targets):
                while current<target:
                    if not cap.grab():raise ValueError('Could not decode a dense clip')
                    current+=1
                ok,frame=cap.read();current+=1;attempted+=1
                if not ok:raise ValueError('Could not read a dense frame')
                detections=detect_faces_yunet(frame,detector,640)
                boxes=[(j,clip_face_box(frame,d['bbox_xywh'])) for j,d in enumerate(detections)]
                boxes=[(j,b) for j,b in boxes if b is not None]
                ids=tracker.update([b for j,b in boxes]);primary=max(range(len(boxes)),key=lambda j:boxes[j][1][2]*boxes[j][1][3],default=None)
                if primary is None:
                    if segment:segments.append(segment);segment=[]
                    last_step=None;continue
                j,box=boxes[primary];track=ids[primary]
                if last_step!=step-1 or track!=last_track:
                    if segment:segments.append(segment)
                    segment=[]
                pixels=(preprocess_face(crop_face(frame,box))*255).round().clip(0,255).astype('uint8')
                encoded=io.BytesIO();Image.fromarray(pixels).save(encoded,format='JPEG',quality=92)
                payload=encoded.getvalue()
                with Image.open(io.BytesIO(payload)) as im:pixels=np.asarray(im.convert('RGB')).copy()
                i=len(images);images.append((pixels,payload));segment.append(i)
                frames.append({'frame_index':target,'timestamp_seconds_estimated':target/fps,'clip':clip,
                    'track_id':track,'confidence':detections[j]['confidence'],'bbox_xywh':list(box)})
                last_track=track;last_step=step
            if segment:segments.append(segment)
            # Each requested clip contributes at most one contiguous primary-face track.
            segment=max(segments,key=len,default=[])
            if len(segment)>=8:windows.append(segment)
    finally:cap.release()
    return {'images':images,'frames':frames,'windows':windows,'attempted':attempted,'info':info}


def paths(video):return RUN/'dense'/digest_text(video['video_id'])


def prepare(v):
    out=paths(v);meta=out.with_suffix('.json');npz=out.with_suffix('.npz')
    if meta.exists():
        r=json.loads(meta.read_text());assert r['video']==v and digest(npz)==r['arrays_sha256'];return v['video_id']
    assert Path(v['video_path']).exists() and digest(v['video_path'])==v['video_sha256']
    r=extract(v['video_path']);blobs=[p for image,p in r['images']]
    offsets=np.cumsum([0,*[len(b) for b in blobs]],dtype=np.int64)
    tmp=out.with_suffix('.tmp.npz');np.savez_compressed(tmp,jpeg=np.frombuffer(b''.join(blobs),dtype='uint8'),offsets=offsets);tmp.replace(npz)
    write_json(meta,{'video':v,'frames':r['frames'],'windows':r['windows'],'attempted':r['attempted'],
        'info':r['info'],'arrays_sha256':digest(npz),'sampling_fps':8})
    return v['video_id']


def read_images(v):
    p=paths(v);r=json.loads(p.with_suffix('.json').read_text());assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256']
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:
        blob=a['jpeg'];offsets=a['offsets'];images=[]
        for i in range(len(offsets)-1):
            with Image.open(io.BytesIO(blob[offsets[i]:offsets[i+1]].tobytes())) as im:images.append(np.asarray(im.convert('RGB')).copy())
    return images,r


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    m=initialize();out=RUN/'dense';out.mkdir(exist_ok=True)
    config={'protocol_sha256':digest(RUN/'protocol.json'),'source_sha256':digest(__file__),'storage':'label-independent JPEG92 primary faces','videos':len(m['videos'])}
    lock_config(out/'config.json',config)
    if (out/'complete.json').exists():return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,video_id in enumerate(pool.map(prepare,m['videos'],chunksize=1),1):
            if i%25==0 or i==len(m['videos']):
                write_json(RUN/'dense_status.json',{'stage':'dense_face_preparation','completed':i,'expected':len(m['videos'])})
                print('Dense face clips',i,'/',len(m['videos']),flush=True)
    write_json(out/'complete.json',{'videos':len(m['videos']),'config_sha256':digest(out/'config.json')})


if __name__=='__main__':main()
