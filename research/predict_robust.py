"""Persistent candidate inference for robustness diagnostics, without fusion."""
from collections import defaultdict
import json
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
import torch
from .full_ffpp import digest,write_json
from .motion_learning import predict
from .mouth_speech import load_encoder,encode
from .robust_common import ROOT,RUN,select_tracks
from .robust_frequency import extract as frequency_extract,pool_scores
from .robust_motion_extract import extract as motion_extract
from .robust_motion_model import aggregate
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .video_utils import create_yunet_detector,detect_faces_yunet,clip_face_box,iter_sampled_frames,crop_face,preprocess_face


class RobustPredictor:
    def __init__(self,cache):
        torch.set_num_threads(1);self.device='mps' if torch.backends.mps.is_available() else 'cpu'
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.spatial={n:load_checkpoint(RUN/'spatial'/n/'selected.pt',torch.device(self.device))[0]
            for n in ('matched_pairs','matched_pairs_blends')}
        self.frequency=joblib.load(RUN/'frequency/classifier.joblib')
        self.frequency_info=json.loads((RUN/'frequency/model.json').read_text())
        self.motion=joblib.load(RUN/'motion/classifiers.joblib')
        self.mouth=load_encoder('cpu');self.mouth.tcn=torch.nn.Identity();self.mouth=self.mouth.to(self.device)
        self.cache_config={'extractor':digest(Path(__file__).with_name('robust_motion_extract.py')),
            'tracking':digest(Path(__file__).with_name('robust_tracking.py')),
            'frequency':digest(Path(__file__).with_name('robust_frequency.py')),
            'mouth':digest(RUN/'mouth/config.json')}

    def __call__(self,video):
        path=Path(video['video_path']);sha=digest(path);assert sha==video['video_sha256']
        score={};transform=image_transform();images=[];detector=create_yunet_detector(score_threshold=.85)
        for _,_,frame in iter_sampled_frames(path,1.):
            boxes=[clip_face_box(frame,d['bbox_xywh']) for d in detect_faces_yunet(frame,detector,640)]
            box=max((b for b in boxes if b is not None),key=lambda b:b[2]*b[3],default=None)
            if box:
                pixels=(preprocess_face(crop_face(frame,box))*255).round().clip(0,255).astype('uint8')
                images.append(transform(Image.fromarray(pixels)))
        for name,model in self.spatial.items():
            values=[]
            with torch.inference_mode():
                for start in range(0,len(images),32):values.extend(model(torch.stack(images[start:start+32]).to(self.device)).sigmoid().cpu().tolist())
            score['spatial_'+name]=float(np.mean(values)) if len(values)>=3 else None
        cache=self.cache/(sha+'.json')
        if cache.exists():
            raw=json.loads(cache.read_text());assert raw['config']==self.cache_config
        else:
            motion=motion_extract(path);clips=motion.pop('mouths');chosen=[];by_track=defaultdict(list)
            for i,clip in enumerate(clips):
                if clip.shape==(29,96,96):by_track[motion['windows'][i]['track_id']].append(i)
            for ids in by_track.values():chosen.extend(ids[i] for i in np.unique(np.linspace(0,len(ids)-1,min(3,len(ids))).astype(int)))
            embeddings=encode(self.mouth,[clips[i] for i in chosen],self.device) if chosen else []
            mouth=[{'track_id':motion['windows'][i]['track_id'],'features':f.tolist()} for i,f in zip(chosen,embeddings,strict=True)]
            frequency,windows=frequency_extract(path)
            raw={'config':self.cache_config,'motion':motion,'mouth':mouth,'frequency':frequency.tolist(),'frequency_windows':windows}
            write_json(cache,raw)
        frequency=np.asarray(raw['frequency'],dtype='float32').reshape(-1,1030)
        window_scores=predict(self.frequency,frequency) if len(frequency) else []
        rows=pool_scores([video]*len(window_scores),window_scores,self.frequency_info['pooling'])
        score['frequency']=rows[0]['score'] if rows else None
        named=[];head_scores={}
        for key,head in self.motion['heads'].items():
            if key=='mouth_speech':
                windows=raw['mouth'];x=np.asarray([w['features'] for w in windows],dtype='float32');sequences=None
            else:
                windows=[w for w in raw['motion']['windows'] if key in w['features']]
                x=np.asarray([w['features'][key] for w in windows],dtype='float32')
                sequences=np.asarray([w['sequence'] for w in windows],dtype='float32') if head['kind']=='sequence_tcn' else None
            owners=[{**video,'track_id':w['track_id']} for w in windows]
            values=predict(head,x,sequences) if len(windows) else []
            rows=select_tracks(owners,values);value=rows[0]['score'] if rows else None
            head_scores[key]={video['video_id']:value} if value is not None else {}
            named.append({'key':key,'score':value,'decision_threshold':head['threshold'],
                'status':'complete' if value is not None else 'unavailable'})
        rows=aggregate(self.motion['aggregate'],head_scores,[video]);score['motion']=rows[0]['score'] if rows else None
        return {'scores':score,'motion_classifiers':named,'motion_diagnostics':raw['motion']['diagnostics'],
            'frequency_timeline':[{**w,'score':float(s)} for w,s in zip(raw['frequency_windows'],window_scores,strict=True)],
            'spatial_samples':len(images),'device':self.device}
