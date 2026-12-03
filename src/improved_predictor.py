"""Frozen improvement pipeline, using unchanged original uploads and scorers."""
from collections import defaultdict
import json
from pathlib import Path
import cv2
import joblib
import numpy as np
from PIL import Image
import torch
from .full_ffpp import digest
from .fusion import BRANCHES,valid_score
from .improvement_features import spectrum,crop_quality
from .improvement_models import BranchHead,score_record
from .improvement_ensemble import ensemble_predict
from .improvement_motion import predict as motion_predict
from .select_improvement_branches import calibrated
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .video_utils import crop_face,preprocess_face

ROOT=Path(__file__).resolve().parents[1]


class ImprovedPredictor:
    def __init__(self,path,device='cpu'):
        self.path=Path(path);self.config=json.loads(self.path.read_text());self.device=torch.device(device)
        if self.config['format']!='improved_pipeline_v4':raise ValueError('Unexpected pipeline format')
        for relative,sha in self.config['source_sha256'].items():assert digest(ROOT/relative)==sha,'Pipeline runtime changed: '+relative
        for binding in self.config['base_bindings'].values():assert digest(ROOT/binding['path'])==binding['sha256']
        assert digest(ROOT/self.config['encoder'])==self.config['encoder_sha256']
        assert digest(ROOT/self.config['fusion_path'])==self.config['fusion_sha256']
        self.fusion=joblib.load(ROOT/self.config['fusion_path']);self.heads={};self.motion=None
        for branch,descriptor in self.config['branches'].items():
            if 'path' in descriptor:assert digest(ROOT/descriptor['path'])==descriptor['weights_sha256']
            if descriptor['family']=='head':
                saved=torch.load(ROOT/descriptor['path'],map_location='cpu',weights_only=True)
                model=BranchHead(descriptor['kind']);model.load_state_dict(saved['state']);self.heads[branch]=model.to(self.device).eval()
            elif descriptor['family']=='motion_partial':
                assert digest(ROOT/descriptor['source_motion_model'])==descriptor['source_motion_sha256']
                self.motion=joblib.load(ROOT/descriptor['path'])
        self.encoder=load_checkpoint(ROOT/self.config['encoder'],self.device)[0] if any(b in self.heads for b in ('spatial','temporal')) else None

    def observations(self,video,data):
        cap=cv2.VideoCapture(str(video));transform=image_transform();images=[];spectra=[];q=[];conf=[];frames=[];windows=[];segments=defaultdict(list);previous={}
        try:
            for step,frame in enumerate(data['frames']):
                detection=next((d for d in frame['detections'] if d.get('selected_for_spatial') and d.get('crop_bbox_xywh')),None)
                if detection is None:continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame['frame_index']);ok,pixels=cap.read()
                if not ok:raise ValueError('Could not decode a selected source frame')
                pixels=(preprocess_face(crop_face(pixels,detection['crop_bbox_xywh']))*255).round().clip(0,255).astype('uint8')
                i=len(images);images.append(transform(Image.fromarray(pixels)));spectra.append(spectrum(pixels));q.append(crop_quality(pixels));conf.append(detection['confidence'])
                frames.append({'frame_index':frame['frame_index'],'result_frame':step,'timestamp_seconds_estimated':frame['timestamp_seconds_estimated']})
                track=detection['track_id']
                if previous.get(track)!=step-1:segments[track].append([])
                segments[track][-1].append(i);previous[track]=step
        finally:cap.release()
        for parts in segments.values():
            for part in parts:
                windows.extend(part[i:i+8] for i in range(0,len(part),8) if len(part[i:i+8])>=3)
        features=[]
        if self.encoder is not None:
            with torch.inference_mode():
                for i in range(0,len(images),32):features.append(self.encoder.encode(torch.stack(images[i:i+32]).to(self.device)).cpu().numpy())
        embeddings=np.concatenate(features).astype('float32') if features else np.zeros((len(images),512),dtype='float32')
        ids=np.unique(np.linspace(0,max(0,len(images)-1),min(8,len(images))).astype(int))
        quality=np.r_[np.mean(q,axis=0) if q else np.zeros(4),np.mean(conf) if conf else 0,len(images)/max(1,len(data['frames']))].astype('float32')
        return {'frames':frames,'windows':windows,'arrays':{'features':embeddings,
            'spectra':np.asarray([spectra[i] for i in ids],dtype='float16').reshape(-1,3,32,32),'spectral_ids':ids,'quality':quality}}

    def attach(self,video,data):
        record=self.observations(video,data);scores=[];summaries=[];original=[]
        for branch in BRANCHES:
            descriptor=self.config['branches'][branch];value=data['branches'].get(branch,{})
            source=value.get('score') if value.get('status')=='complete' else None;original.append(source)
            summary=[0.,0.,0.]
            if descriptor['family']=='head':
                detail=score_record(self.heads[branch],record,self.device,details=True)
                source=detail['score'] if detail else None;summary=detail['window_summary'] if detail else summary
            elif descriptor['family']=='motion_partial':
                checks={c['key']:c['score'] for c in value.get('classifiers',[]) if c.get('status')=='complete' and valid_score(c.get('score'))}
                vector=np.asarray([[checks.get(k,np.nan) for k in self.motion['keys']]],dtype='float32')
                source=float(motion_predict(self.motion,vector)[0]) if np.isfinite(vector).sum()>=self.motion['minimum_heads'] else None
            score=float(calibrated([source],descriptor['calibration'])[0]) if source is not None else None
            scores.append(score)
            if branch!='motion':summaries.extend(summary)
            data['branches'][branch]={**value,'score':score,'status':'complete' if score is not None else 'insufficient_evidence',
                'decision_threshold':descriptor['threshold'],'score_type':'validation-calibrated branch score','pipeline_model_id':'improve_v4',
                'model_variant':descriptor['selected_candidate'],'raw_score':source}
            if descriptor['family']!='current':
                for key in ('checkpoint_sha256','model_sha256','model_report_sha256'):data['branches'][branch].pop(key,None)
                data['branches'][branch]['checkpoint_sha256']=descriptor['weights_sha256']
                if descriptor['family']=='head' and branch in ('spatial','temporal'):data['branches'][branch]['encoder_checkpoint_sha256']=self.config['encoder_sha256']
                if branch=='frequency':data['branches'][branch]['sampling_interval_seconds']=1.
            if branch=='spatial':
                # Preserve the original raw-spatial API/graph units. The branch
                # object supplies the calibrated score displayed and fused.
                data['spatial_score']=source;data['score_type']='raw mean of selected spatial head scores'
                cut=np.clip(descriptor['threshold'],.0001,.9999);c=descriptor['calibration'];z=(np.log(cut/(1-cut))-c['bias'])/c['slope'];raw_cut=float(1/(1+np.exp(-z)))
                data['decision_threshold']=raw_cut
                if descriptor['family']=='head' and len(record['frames']):
                    with torch.inference_mode():frame_scores=self.heads[branch](torch.from_numpy(record['arrays']['features']).to(self.device)).sigmoid().cpu().tolist()
                    for item,p in zip(record['frames'],frame_scores,strict=True):
                        frame=data['frames'][item['result_frame']];frame['spatial_score']=float(p)
                        for d in frame['detections']:
                            if d.get('selected_for_spatial'):d['spatial_score']=float(p)
                data['prediction']='inconclusive' if score is None else 'manipulated' if score>=descriptor['threshold'] else 'authentic'
                data['suspicious_samples']=[{'frame_index':r['frame_index'],'timestamp_seconds_estimated':r['timestamp_seconds_estimated'],'score':r['spatial_score']} for r in data['frames'] if r['spatial_score'] is not None and r['spatial_score']>=raw_cut]
        row={'branch_scores':scores,'original_scores':original,'quality':record['arrays']['quality'].tolist(),'window_summaries':summaries}
        p,w,count,_=ensemble_predict(self.fusion,[row]);ready=count[0]>=2
        data['fusion']={'status':'complete' if ready else 'insufficient_evidence','score':float(p[0]) if ready else None,
            'prediction':'inconclusive' if not ready else 'manipulated' if p[0]>=self.config['threshold'] else 'authentic',
            'decision_threshold':self.config['threshold'],'available_branches':int(count[0]),'model_id':'improve_v4',
            'score_type':'validation-selected fusion score; not a probability guarantee'}
        if self.fusion['family']=='gate':data['fusion']['weights']=dict(zip(BRANCHES,w[0].tolist(),strict=True))
        if data.get('recheck',{}).get('result') is not None:self.attach(video,data['recheck']['result'])
        return data
