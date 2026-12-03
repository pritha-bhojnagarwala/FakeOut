"""Efficient paired benchmark inference; no domain label is an input feature."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.special import expit
import joblib
import torch

from .face_tracking import FaceTracker
from .full_ffpp import digest,write_json
from .motion_shared import extract_shared
from .mouth_speech import load_encoder,encode,WEIGHTS
from .predict_motion_shared import motion_result
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .train_frequency_fft import extract as frequency_extract
from .motion_learning import predict
from .train_temporal import TemporalModel
from .video_utils import create_yunet_detector,clip_face_box,detect_faces_yunet,iter_sampled_frames,preprocess_face,crop_face

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1'


class PairPredictor:
    def __init__(self,cache):
        torch.set_num_threads(1)
        self.device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
        self.spatial={};self.temporal={};self.cutoffs={}
        for name,path,temporal in [('baseline',ROOT/'runs/spatial_full_local_fresh_v1/selected.pt',ROOT/'runs/temporal_gru_v1'),
            ('candidate',RUN/'spatial/selected.pt',RUN/'temporal')]:
            model,packet=load_checkpoint(path,self.device);self.spatial[name]=model
            lock=json.loads((temporal/'test_selection_lock.json').read_text())
            assert digest(path)==lock['spatial_checkpoint_sha256'] and digest(temporal/'best.pt')==lock['checkpoint_sha256']
            saved=torch.load(temporal/'best.pt',map_location='cpu',weights_only=True)
            rnn=TemporalModel().eval();rnn.load_state_dict(saved['model_state_dict']);self.temporal[name]=rnn
            self.cutoffs[name]={'spatial':packet['decision_threshold'],'temporal':lock['threshold']}
        self.frequency_old=json.loads((ROOT/'runs/frequency_fft_v1/report.json').read_text())['results']['dct_fft']
        self.frequency_new=joblib.load(RUN/'frequency/classifier.joblib')
        self.mouth=load_encoder('cpu');self.mouth.tcn=torch.nn.Identity();self.mouth=self.mouth.to(self.device)
        self.cache_definition={'shared':digest(Path(__file__).with_name('motion_shared.py')),
            'driver':digest(__file__),'mouth_source':digest(Path(__file__).with_name('mouth_speech.py')),'mouth_weights':digest(WEIGHTS)}

    def motion_data(self,video):
        key=hashlib.sha256(json.dumps({'video':digest(video),'definition':self.cache_definition},sort_keys=True).encode()).hexdigest()
        path=self.cache/(key+'.json')
        if path.exists():
            value=json.loads(path.read_text());data=value['data']
            assert hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()==value['checksum']
            return data
        data=extract_shared(video,mode='dense',include_mouth=True)
        candidates=[i for i,w in enumerate(data['windows']) if data['mouths'][i].shape==(29,96,96) and (w['samples']-1)/(w['end_seconds']-w['start_seconds'])>=23]
        chosen=[candidates[i] for i in np.unique(np.linspace(0,len(candidates)-1,min(3,len(candidates))).astype(int))] if candidates else []
        clips=[data['mouths'][i] for i in chosen]
        vectors=encode(self.mouth,clips,str(self.device)) if clips else []
        data['mouth_embeddings']=[{**{k:data['windows'][i][k] for k in ('start_seconds','end_seconds')},'features':v.tolist()} for i,v in zip(chosen,vectors,strict=True)]
        data.pop('mouths');encoded=json.dumps(data,sort_keys=True,allow_nan=False).encode()
        write_json(path,{'data':data,'checksum':hashlib.sha256(encoded).hexdigest()})
        return data

    def __call__(self,video):
        detector=create_yunet_detector(score_threshold=.85);tracker=FaceTracker();transform=image_transform()
        images=[];segments=defaultdict(list);previous={};multiple_faces=0;sampled_frames=0
        for step,(_,_,frame) in enumerate(iter_sampled_frames(video,1.)):
            detections=detect_faces_yunet(frame,detector,640)
            valid=[(i,clip_face_box(frame,d['bbox_xywh'])) for i,d in enumerate(detections)]
            valid=[(i,b) for i,b in valid if b is not None]
            sampled_frames+=1;multiple_faces+=len(valid)>1
            tracks=dict(zip((i for i,_ in valid),tracker.update([b for _,b in valid]),strict=True))
            primary=max(valid,key=lambda r:r[1][2]*r[1][3],default=None)
            if primary:
                i,box=primary;track=tracks[i]
                if previous.get(track)!=step-1:segments[track].append([])
                segments[track][-1].append(len(images));previous[track]=step
                pixels=(preprocess_face(crop_face(frame,box))*255).round().clip(0,255).astype('uint8')
                images.append(transform(Image.fromarray(pixels)))
        windows=[s[i:i+8] for track in segments.values() for s in track for i in range(0,len(s),8) if len(s[i:i+8])>=3]
        result={name:{} for name in self.spatial}
        for name,model in self.spatial.items():
            features=[];scores=[]
            with torch.inference_mode():
                for start in range(0,len(images),32):
                    values=model.encode(torch.stack(images[start:start+32]).to(self.device));features.append(values.cpu())
                    scores.extend(model.classifier(values).squeeze(-1).sigmoid().cpu().tolist())
                result[name]['spatial']=float(np.mean(scores)) if len(scores)>=3 else None
                if windows:
                    embeddings=torch.cat(features);indices=torch.tensor([w+[w[-1]]*(8-len(w)) for w in windows])
                    lengths=torch.tensor([len(w) for w in windows]);values=embeddings[indices]
                    predictions=[]
                    for start in range(0,len(windows),128):predictions.extend(self.temporal[name](values[start:start+128],lengths[start:start+128]).sigmoid().tolist())
                    result[name]['temporal']=float(np.mean(predictions))
                else:result[name]['temporal']=None
        frequency=frequency_extract({'video_path':str(video)})
        result['baseline']['frequency']=None;result['candidate']['frequency']=None
        if frequency is not None:
            m=self.frequency_old['model']
            result['baseline']['frequency']=float(expit(((frequency-m['mean'])/m['scale'])@m['coefficients']+m['intercept']))
            result['candidate']['frequency']=float(predict(self.frequency_new,np.asarray([frequency]))[0])
        data=self.motion_data(video)
        named={}
        for name,path in [('baseline',ROOT/'runs/motion_upgrade_hybrid_v1/model.json'),('candidate',RUN/'motion/model.json')]:
            motion=motion_result(data,path);result[name]['motion']=motion['score'];named[name]=motion['classifiers']
        return {'scores':result,'motion_classifiers':named,'spatial_samples':len(images),'temporal_windows':len(windows),
            'sampled_frames':sampled_frames,'multiple_face_samples':multiple_faces,'device':str(self.device)}
