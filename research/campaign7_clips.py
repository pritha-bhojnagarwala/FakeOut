"""Matched raw/registered clips and full-video-degraded training pairs."""
from concurrent.futures import ProcessPoolExecutor
import io,subprocess,tempfile,shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .campaign7_common import ROOT,RUN,read,manifest,key,status
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .experiment5_dense import read_images,extract

MASTER={};DETECTOR=None
REFERENCE=np.array([[72,80],[152,80],[112,120]],dtype='float64')

def worker_init():
    global MASTER,DETECTOR
    cv2.setNumThreads(1);MASTER={v['video_id']:v for v in read(ROOT/'runs/improve_v4/manifest.json')['videos']}
    DETECTOR=cv2.FaceDetectorYN.create(str(ROOT/'models/face_detection_yunet_2026may.onnx'),'',(224,224),.8,.3,5000)

def similarity(points,target=REFERENCE):
    a=np.asarray(points,dtype='float64');b=np.asarray(target,dtype='float64');ac=a-a.mean(0);bc=b-b.mean(0)
    if not np.isfinite(a).all() or np.sum(ac*ac)<1e-8:raise ValueError('Degenerate registration')
    u,s,vh=np.linalg.svd(ac.T@bc);correction=np.eye(2);correction[-1,-1]=np.sign(np.linalg.det(u@vh));rotation=u@correction@vh
    scale=float(np.sum(s*np.diag(correction))/np.sum(ac*ac));matrix=(scale*rotation).T;translation=b.mean(0)-matrix@a.mean(0)
    return np.c_[matrix,translation].astype('float32')

def register(image):
    global DETECTOR
    if DETECTOR is None:worker_init()
    _,faces=DETECTOR.detect(np.asarray(image)[:,:,::-1].copy())
    if faces is None:return None,'no_landmarks',None
    face=max(faces,key=lambda f:float(f[2]*f[3]));points=face[4:10].reshape(3,2).astype('float64');points[:2]=points[:2][np.argsort(points[:2,0])]
    if np.linalg.norm(points[1]-points[0])<8:return None,'tiny_eye_baseline',None
    transform=similarity(points);scale=float(np.linalg.norm(transform[0,:2]));roll=float(np.degrees(np.arctan2(points[1,1]-points[0,1],points[1,0]-points[0,0])))
    if not .4<=scale<=5 or abs(roll)>50:return None,'unstable_geometry',None
    return cv2.warpAffine(image,transform,(224,224),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101),'ok',transform.tolist()

def encode(image):
    if image is None:return b''
    stream=io.BytesIO();Image.fromarray(image).save(stream,format='JPEG',quality=92);return stream.getvalue()

def pack(blobs):return np.frombuffer(b''.join(blobs),dtype='uint8'),np.cumsum([0,*[len(b) for b in blobs]],dtype=np.int64)

def unpack(arrays,kind,ids):
    blob=arrays[kind+'_jpeg'];offsets=arrays[kind+'_offsets'];images=[]
    for i in ids:
        payload=blob[offsets[i]:offsets[i+1]].tobytes();assert payload,'Requested unavailable crop'
        with Image.open(io.BytesIO(payload)) as image:images.append(np.asarray(image.convert('RGB')).copy())
    return images

def longest_valid(window,valid):
    segments=[];current=[]
    for i in window:
        if valid[i]:current.append(i)
        elif current:segments.append(current);current=[]
    if current:segments.append(current)
    best=max(segments,key=len,default=[])
    return best if len(best)>=8 else []

def box_iou(a,b,ia,ib):
    aa=np.asarray(a['bbox_xywh'],dtype=float)/[ia['width'],ia['height'],ia['width'],ia['height']]
    bb=np.asarray(b['bbox_xywh'],dtype=float)/[ib['width'],ib['height'],ib['width'],ib['height']]
    intersection=np.maximum(0,np.minimum(aa[:2]+aa[2:],bb[:2]+bb[2:])-np.maximum(aa[:2],bb[:2])).prod()
    return float(intersection/max(aa[2:].prod()+bb[2:].prod()-intersection,1e-8))

def cooked(raw,degraded=None):
    images=[p for p,payload in raw['images']];registered=[];valid=[];reasons=[];transforms=[]
    for image in images:
        aligned,reason,transform=register(image);registered.append(aligned);valid.append(aligned is not None);reasons.append(reason);transforms.append(transform)
    paired=[None]*len(images);pair_valid=[False]*len(images)
    if degraded is not None:
        lookup={(f['clip'],f['frame_index']):i for i,f in enumerate(degraded['frames'])}
        # Only original contiguous degraded tracks qualify; a missed detection cannot be bridged.
        track_members={i:j for j,w in enumerate(degraded['windows']) for i in w}
        for i,f in enumerate(raw['frames']):
            j=lookup.get((f['clip'],f['frame_index']))
            if j is None or j not in track_members or not valid[i]:continue
            if box_iou(f,degraded['frames'][j],raw['info'],degraded['info'])<.4:continue
            aligned,reason,transform=register(degraded['images'][j][0]);paired[i]=aligned;pair_valid[i]=aligned is not None
    windows=[];available=[]
    for w in raw['windows']:
        matched=longest_valid(w,pair_valid) if degraded is not None else []
        if matched:windows.append(matched);available.append(True)
        else:
            matched=longest_valid(w,valid)
            if matched:windows.append(matched);available.append(False)
    arrays={}
    for name,pixels in [('raw',images),('aligned',registered),('degraded',paired)]:
        blob,offsets=pack([encode(p) for p in pixels]);arrays[name+'_jpeg']=blob;arrays[name+'_offsets']=offsets
    return arrays,{'windows':windows,'pair_available':available,'raw_windows':raw['windows'],'frames':raw['frames'],
        'registration_valid':valid,'registration_reasons':reasons,'registration_transforms':transforms,'info':raw['info'],
        'degraded_pair_valid':pair_valid,'attempted':raw['attempted']}

def prepare(v):
    out=RUN/'clips'/key(v['video_id']);meta=out.with_suffix('.json')
    if meta.exists():r=read(meta);assert r['video']==v and digest(out.with_suffix('.npz'))==r['arrays_sha256'];return
    legacy=MASTER[v['video_id']];images,raw=read_images(legacy);raw['images']=[(p,None) for p in images];degraded=None
    if v['partition']=='train':
        assert digest(v['video_path'])==v['video_sha256']
        with tempfile.TemporaryDirectory(dir=RUN/'clips') as temporary:
            path=Path(temporary)/'compressed.mp4';subprocess.run([shutil.which('ffmpeg'),'-hide_banner','-loglevel','error','-i',v['video_path'],'-map','0:v:0','-an','-vf','scale=-2:360',
                '-c:v','libx264','-crf','32','-preset','veryfast','-pix_fmt','yuv420p','-threads','1','-y',str(path)],check=True,capture_output=True,timeout=600)
            degraded=extract(path)
    arrays,r=cooked(raw,degraded);temporary=out.with_suffix('.tmp.npz');np.savez_compressed(temporary,**arrays);temporary.replace(out.with_suffix('.npz'))
    write_json(meta,{'video':v,**r,'arrays_sha256':digest(out.with_suffix('.npz'))})

def load_meta():return [read(RUN/'clips'/(key(v['video_id'])+'.json')) for v in manifest()['videos'] if v['partition']!='excluded_identity']

def main():
    out=RUN/'clips';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    videos=[v for v in manifest()['videos'] if v['partition']!='excluded_identity'];lock_config(out/'config.json',{'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),
        'raw_config_sha256':digest(ROOT/'runs/experiments_v5/dense/config.json'),'yunet_sha256':digest(ROOT/'models/face_detection_yunet_2026may.onnx'),
        'storage':'All raw/aligned/degraded views share the same second JPEG92 round-trip; legacy v6 GRU uses its original once-stored cache separately.'})
    with ProcessPoolExecutor(max_workers=4,initializer=worker_init) as pool:
        for i,_ in enumerate(pool.map(prepare,videos,chunksize=1),1):
            if i%25==0:write_json(RUN/'clips_status.json',{'completed':i,'expected':len(videos)});print('Aligned/degraded preparation',i,'/',len(videos),flush=True)
    rows=load_meta();write_json(out/'coverage.json',{'videos':len(rows),'source_windows':sum(len(r['raw_windows']) for r in rows),'matched_windows':sum(len(r['windows']) for r in rows),
        'paired_training_windows':sum(sum(r['pair_available']) for r in rows if r['video']['partition']=='train'),'eligible_training_videos':sum(bool(r['windows']) for r in rows if r['video']['partition']=='train')})
    write_json(out/'complete.json',{'state':'complete','videos':len(rows),'config_sha256':digest(out/'config.json')})

if __name__=='__main__':main()
