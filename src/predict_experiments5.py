"""Runtime for validated dense evidence, bounded fusion and selective rechecking."""
from collections import defaultdict
import argparse,json,sys,time
from pathlib import Path
import cv2
import numpy as np
import torch
from . import predict_spatial
from .predict_anchored import AnchoredPredictor
from .experiment5_common import ROOT,logit,sigmoid
from .experiment5_uncertainty import Rechecker
from .experiment5_temporal import Temporal,scores
from .experiment5_features import encode_images,storage_pixels
from .experiment5_fusion import evidence,predict
from .experiment5_dense import extract
from .select_improvement_branches import calibrated
from .video_utils import crop_face,preprocess_face
from .full_ffpp import digest


class FivePredictor:
    def __init__(self,path,device='cpu'):
        self.config=json.loads(Path(path).read_text());assert self.config['format']=='five_experiments_pipeline_v5'
        for p,sha in self.config['bindings_sha256'].items():assert digest(ROOT/p)==sha,'Changed dependency: '+p
        for p,sha in self.config['sources_sha256'].items():assert digest(ROOT/p)==sha,'Changed runtime: '+p
        self.inner=AnchoredPredictor(ROOT/self.config['baseline']);self.model=json.loads((ROOT/self.config['weights']).read_text())
        self.policy=json.loads((ROOT/self.config['policy']).read_text());self.extra=None;self.sparse_model=None;self.device=torch.device(device)
        if not self.model.get('baseline_only',False):self.load_evidence()

    def load_evidence(self):
        self.extra=Rechecker(str(self.device))
        if self.extra.branches['temporal_kind']=='sparse':
            self.sparse_model=Temporal().to(self.device);self.sparse_model.load_state_dict(torch.load(ROOT/'runs/experiments_v5/temporal/sparse/best.pt',map_location='cpu',weights_only=True)['state']);self.sparse_model.eval()

    def row(self,video,data):
        branches=self.extra.branches;c=branches['calibrations'];images=[];windows=[];parts=defaultdict(list);last={};frames=[]
        cap=cv2.VideoCapture(str(video))
        try:
            for step,f in enumerate(data['frames']):
                d=next((d for d in f['detections'] if d.get('selected_for_spatial') and d.get('crop_bbox_xywh')),None)
                if d is None:continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,f['frame_index']);ok,pixels=cap.read()
                if not ok:raise ValueError('Source frame unavailable')
                image=storage_pixels((preprocess_face(crop_face(pixels,d['crop_bbox_xywh']))*255).round().clip(0,255).astype('uint8'))
                track=d['track_id'];i=len(images);images.append(image);frames.append(step)
                if last.get(track)!=step-1:parts[track].append([])
                parts[track][-1].append(i);last[track]=step
        finally:cap.release()
        for segments in parts.values():
            for segment in segments:windows.extend(segment[i:i+8] for i in range(0,len(segment),8) if len(segment[i:i+8])>=3)
        emb,spatial,freq=encode_images(self.extra.encoder,None,images,self.device)
        frame_scores=spatial.tolist();spatial=float(calibrated([np.mean(spatial)],c['spatial']['calibration'])[0]) if len(spatial)>=3 else None
        raw=extract(video,offset=float(data.get('sampling',{}).get('start_offset_seconds',0.)));pixels=[p for p,b in raw['images']]
        from .experiment5_features import make_record
        arrays=make_record(self.extra.encoder,self.extra.frequency,pixels,raw,self.device)
        dense={'video':{},'arrays':{'dense_'+k:v for k,v in arrays.items()},'dense_windows':raw['windows'],'dense_frames':raw['frames']}
        dense_scores=scores(self.extra.temporal,[dense],'dense',self.device);values=dense_scores[0]['window_scores'] if dense_scores else []
        local,times=evidence(dense,values,c['spatial']['calibration'],c['dense']['calibration'],branches['frequency_calibration'])
        kind=branches['temporal_kind'];temporal=None
        if kind=='dense':temporal=dense_scores[0]['score'] if dense_scores else None
        else:
            r={'video':{},'arrays':{'sparse_features':emb},'sparse_windows':windows};sparse=scores(self.sparse_model,[r],'sparse',self.device)
            temporal=sparse[0]['score'] if sparse else None
        temporal=float(calibrated([temporal],c[kind]['calibration'])[0]) if temporal is not None else None
        from .fusion import BRANCHES
        return {'baseline':data['fusion']['score'],'branch_scores':[data['branches'][b]['adapted_score'] for b in BRANCHES],
            'new_scores':[spatial,temporal,float(np.mean([p[2] for p in local])) if local else None],'local':local,'times':times,
            'sparse_frame_scores':frame_scores,'sparse_result_indices':frames}

    def apply(self,video,data,allow_recheck=True):
        if data.get('fusion',{}).get('status')!='complete':return
        start=time.monotonic();baseline=dict(data['fusion']);row=None;shifted=None
        if self.extra is not None:
            row=self.row(video,data);p=float(predict(self.model,[row])[0])
        else:p=baseline['score']
        cut=self.model['threshold'];near=abs(float(logit(p)-logit(cut)))<self.policy['logit_margin'];recheck={'attempted':False}
        if allow_recheck and near and self.policy['automatic_recheck_enabled'] and self.extra is not None:
            shifted,raw=self.extra.shifted(row,video);second=float(predict(self.model,[shifted])[0])
            usable=bool(shifted['local']) and shifted['times']!=row['times']
            recheck={'attempted':True,'usable':usable,'first_score':p,'shifted_score':second,'windows':shifted['times'],
                'shifted_new_branch_scores':shifted['new_scores'],'phase_seconds':.5}
            if usable:p=float(sigmoid((logit(p)+logit(second))/2))
        uncertain=self.policy['uncertainty_enabled'] and abs(float(logit(p)-logit(cut)))<self.policy['logit_margin']
        data['fusion']={**baseline,'baseline_model_score':baseline['score'],'model_id':'experiments_v5','score':p,
            'decision_threshold':cut,'prediction':'inconclusive' if uncertain else 'manipulated' if p>=cut else 'authentic',
            'uncertainty':{'status':'uncertain' if uncertain else 'decided','automatic_recheck':recheck},
            'score_type':'validation-calibrated fusion score; not a probability guarantee'}
        data['dense_review_windows']=[{'start_seconds':a,'end_seconds':b,'spatial_score':v[0],'temporal_score':v[1],
            'frequency_score':v[2],'evidence_type':'weak window evidence, not a localized manipulation verdict'} for v,(a,b) in zip(row['local'],row['times'],strict=True)] if row else []
        if row:
            c=self.extra.branches['calibrations'];kind=self.extra.branches['temporal_kind']
            for i,b in enumerate(('spatial','temporal','frequency')):
                value=data['branches'][b];value['previous_version_score']=value.get('score');value['score']=row['new_scores'][i]
                value['status']='complete' if value['score'] is not None else 'insufficient_evidence';value['pipeline_model_id']='experiments_v5'
                value['model_variant']='selected_encoder' if b=='spatial' else kind+'_gru' if b=='temporal' else 'dense_frequency_support'
                value['score_type']='selected follow-up evidence score'
                if b in ('spatial','temporal'):
                    descriptor=json.loads((ROOT/'runs/experiments_v5/encoders/selection.json').read_text())
                    value['encoder_checkpoint_sha256']=descriptor['sha256']
                    value['checkpoint_sha256']=descriptor['sha256'] if b=='spatial' else digest(ROOT/'runs/experiments_v5/temporal'/kind/'best.pt')
                    value['decision_threshold']=c['spatial' if b=='spatial' else kind]['threshold']
                else:value['sampling_interval_seconds']=.125
            for i,p in zip(row['sparse_result_indices'],row['sparse_frame_scores'],strict=True):
                data['frames'][i]['spatial_score']=p
                for d in data['frames'][i]['detections']:
                    if d.get('selected_for_spatial'):d['spatial_score']=p
            data['spatial_score']=float(np.mean(row['sparse_frame_scores'])) if row['sparse_frame_scores'] else None
            cal=c['spatial']['calibration'];data['decision_threshold']=float(sigmoid((logit(c['spatial']['threshold'])-cal['bias'])/cal['slope']))
            data['suspicious_samples']=[{'frame_index':f['frame_index'],'timestamp_seconds_estimated':f['timestamp_seconds_estimated'],'score':f['spatial_score']}
                for f in data['frames'] if f['spatial_score'] is not None and f['spatial_score']>=data['decision_threshold']]
        data['additional_analysis_seconds']=time.monotonic()-start

    def attach(self,video,data):
        self.inner.attach(video,data)
        shifted=data.get('recheck',{}).get('result')
        self.apply(video,data,allow_recheck=shifted is None)
        if shifted is not None:self.apply(video,shifted,allow_recheck=False)
        return data


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--improvement-model',type=Path,required=True);args,remaining=p.parse_known_args()
    torch.set_num_threads(1);pipeline=FivePredictor(args.improvement_model);sys.argv=[sys.argv[0],*remaining];predict_spatial.main()
    out=Path(remaining[remaining.index('--output')+1]);video=Path(remaining[remaining.index('--video')+1]);data=json.loads(out.read_text());pipeline.attach(video,data)
    tmp=out.with_suffix('.v5.tmp');tmp.write_text(json.dumps(data,allow_nan=False));tmp.replace(out);print(json.dumps({'fusion':data['fusion']}),flush=True)


if __name__=='__main__':main()
