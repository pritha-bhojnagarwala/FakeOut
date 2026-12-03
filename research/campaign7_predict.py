"""Identical stored and live preprocessing for the incremental clip candidates."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
from PIL import Image
import torch
from .campaign7_common import ROOT,RUN,read,key
from .campaign7_clips import cooked,unpack
from .campaign7_video import VideoModel,KINDS
from .campaign7_mouth import MouthHead,choose_clips,encode_sequences
from .campaign7_mouth_pretrained import SpeechTemporal
from .campaign7_fusion import predict,logit,FEATURES
from .campaign6_temporal import Temporal,score as legacy_score
from .experiment5_dense import extract
from .experiment5_features import encode_images
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .mouth_speech import load_encoder
from .campaign7_mouth_extract import extract as motion_extract
from .video_utils import get_video_info
from .full_ffpp import digest,write_json


def decode(path,offset=0.,mouth=True):
    raw=extract(path,offset=offset);arrays,meta=cooked(raw)
    clips=[];windows=[]
    if mouth and get_video_info(path)['fps']>=23:
        motion=motion_extract(path);mouths=motion.pop('mouths');record={'motion':motion};store={f'mouth_{i}':a for i,a in enumerate(mouths)}
        ids,clips=choose_clips(record,store,get_video_info(path)['fps']);windows=[motion['windows'][i] for i in ids]
    return {'raw':raw,'arrays':arrays,'meta':meta,'mouth_clips':clips,'mouth_windows':windows}


class Predictor:
    def __init__(self,device='cpu',names=None):
        self.device=torch.device(device);self.names=tuple(FEATURES if names is None else names);self.models={};self.mouth_models={};self.transform=image_transform()
        for kind in KINDS:
            if kind not in self.names:continue
            m=VideoModel(RUN/'warmup/best.pt');m.load_state_dict(torch.load(RUN/'video'/kind/'best.pt',map_location='cpu',weights_only=True)['state']);self.models[kind]=m.to(self.device).eval()
        for kind in ('pooled','tcn','pretrained_tcn'):
            if 'mouth_'+kind not in self.names:continue
            m=SpeechTemporal() if kind=='pretrained_tcn' else MouthHead(kind);m.load_state_dict(torch.load(RUN/'mouth'/kind/'best.pt',map_location='cpu',weights_only=True)['state']);self.mouth_models[kind]=m.to(self.device).eval()
        self.mouth_encoder=None
        if self.mouth_models:
            self.mouth_encoder=load_encoder('cpu');self.mouth_encoder.tcn=torch.nn.Identity();self.mouth_encoder=self.mouth_encoder.to(self.device).eval()
        self.legacy_encoder=None
        if 'legacy_joint' in self.names:
            selected=read(ROOT/'runs/experiments_v6/spatial/selection.json');self.legacy_encoder,_=load_checkpoint(ROOT/selected['path'],self.device)
            self.legacy=Temporal('joint_contrastive').to(self.device);self.legacy.load_state_dict(torch.load(ROOT/'runs/experiments_v6/temporal/joint_contrastive/best.pt',map_location='cpu',weights_only=True)['state']);self.legacy.eval()

    def pixels_prefix(self,pixels,model):
        values=[]
        with torch.inference_mode():
            for start in range(0,len(pixels),32):values.append(model.prefix(torch.stack([self.transform(Image.fromarray(p)) for p in pixels[start:start+32]]).to(self.device)).cpu())
        return torch.cat(values) if values else torch.empty(0,512,7,7)

    def video_scores(self,arrays,meta):
        output={};prefix={}
        for kind,model in self.models.items():
            view='raw' if kind in ('frozen','joint_raw','alternating') else 'aligned';windows=meta['windows']
            if not windows:output[kind]=None;continue
            if view not in prefix:
                ids=sorted({i for w in windows for i in w});pixels=unpack(arrays,view,ids);f=self.pixels_prefix(pixels,model);prefix[view]={i:x for i,x in zip(ids,f,strict=True)}
            values=[]
            with torch.inference_mode():
                for start in range(0,len(windows),8):
                    block=windows[start:start+8];x=torch.stack([torch.stack([prefix[view][i] for i in w+[w[-1]]*(16-len(w))]) for w in block]).to(self.device)
                    values.extend(model(x,torch.tensor([len(w) for w in block])).sigmoid().cpu().tolist())
            output[kind]=float(np.mean(values))
        return output

    def mouth_scores(self,features):
        output={}
        with torch.inference_mode():
            for kind,model in self.mouth_models.items():
                output['mouth_'+kind]=float(model(torch.from_numpy(features.astype('float32')).to(self.device)).sigmoid().mean().cpu()) if len(features) else None
        return output

    def analyze_many(self,items):
        """Batch independent videos; no cross-video pooling or changed observations."""
        outputs=[{'extra_scores':{},'evidence':{'raw_windows':len(d['meta']['raw_windows']),'matched_windows':len(d['meta']['windows']),
            'faces':len(d['meta']['frames']),'registered_faces':sum(d['meta']['registration_valid']),'mouth_windows':len(d.get('mouth_clips',[]))}} for d in items]
        prefix={};reference=next(iter(self.models.values()),None)
        for view in ('raw','aligned'):
            needed=any(('raw' if k in ('frozen','joint_raw','alternating') else 'aligned')==view for k in self.models)
            if not needed:continue
            layouts=[];pixels=[]
            for d in items:
                ids=sorted({i for w in d['meta']['windows'] for i in w});layouts.append((len(pixels),ids));pixels.extend(unpack(d['arrays'],view,ids))
            f=self.pixels_prefix(pixels,reference);prefix[view]=[{i:x for i,x in zip(ids,f[start:start+len(ids)],strict=True)} for start,ids in layouts]
        for kind,model in self.models.items():
            view='raw' if kind in ('frozen','joint_raw','alternating') else 'aligned';sequences=[];lengths=[];owners=[]
            for owner,d in enumerate(items):
                for w in d['meta']['windows']:
                    sequences.append(torch.stack([prefix[view][owner][i] for i in w+[w[-1]]*(16-len(w))]));lengths.append(len(w));owners.append(owner)
            values=[[] for _ in items]
            with torch.inference_mode():
                for start in range(0,len(sequences),8):
                    scores=model(torch.stack(sequences[start:start+8]).to(self.device),torch.tensor(lengths[start:start+8])).sigmoid().cpu().tolist()
                    for owner,value in zip(owners[start:start+8],scores,strict=True):values[owner].append(value)
            for output,v in zip(outputs,values,strict=True):output['extra_scores'][kind]=float(np.mean(v)) if v else None
        if self.mouth_models:
            clips=[];layouts=[]
            for d in items:layouts.append((len(clips),len(d['mouth_clips'])));clips.extend(d['mouth_clips'])
            blocks=[encode_sequences(self.mouth_encoder,clips[start:start+3],self.device) for start in range(0,len(clips),3)]
            f=np.concatenate(blocks).astype('float32') if blocks else np.empty((0,29,512),dtype='float32')
            with torch.inference_mode():
                for kind,model in self.mouth_models.items():
                    values=[]
                    for start in range(0,len(f),32):values.extend(model(torch.from_numpy(f[start:start+32]).to(self.device)).sigmoid().cpu().tolist())
                    for output,(start,n) in zip(outputs,layouts,strict=True):output['extra_scores']['mouth_'+kind]=float(np.mean(values[start:start+n])) if n else None
        if self.legacy_encoder is not None:
            pixels=[];layouts=[]
            for d in items:layouts.append((len(pixels),len(d['raw']['images'])));pixels.extend(p for p,b in d['raw']['images'])
            f,*_=encode_images(self.legacy_encoder,None,pixels,self.device)
            for output,d,(start,n) in zip(outputs,items,layouts,strict=True):
                rows=legacy_score(self.legacy,[{'video':{},'arrays':{'dense_features':f[start:start+n]},'windows':d['raw']['windows']}],self.device);output['extra_scores']['legacy_joint']=rows[0]['score'] if rows else None
        return outputs

    def analyze(self,path=None,decoded=None,offset=0.):
        if decoded is None:decoded=decode(path,offset,mouth=bool(self.mouth_models))
        scores=self.video_scores(decoded['arrays'],decoded['meta'])
        if self.mouth_models:
            features=encode_sequences(self.mouth_encoder,decoded['mouth_clips'],self.device).astype('float32');scores.update(self.mouth_scores(features))
        if self.legacy_encoder is not None:
            # The original v6 GRU saw once-JPEG pixels, never the v7 second JPEG.
            f,*_=encode_images(self.legacy_encoder,None,[p for p,b in decoded['raw']['images']],self.device)
            rows=legacy_score(self.legacy,[{'video':{},'arrays':{'dense_features':f},'windows':decoded['raw']['windows']}],self.device);scores['legacy_joint']=rows[0]['score'] if rows else None
        m=decoded['meta']
        return {'extra_scores':scores,'evidence':{'raw_windows':len(m['raw_windows']),'matched_windows':len(m['windows']),'faces':len(m['frames']),'registered_faces':sum(m['registration_valid']),'mouth_windows':len(decoded.get('mouth_clips',[]))}}


class SevenPredictor:
    def __init__(self,path,device='cpu'):
        from .predict_experiments5 import FivePredictor
        cfg=read(path)
        for p,sha in {**cfg['bindings_sha256'],**cfg['sources_sha256']}.items():assert digest(ROOT/p)==sha,p
        self.inner=FivePredictor(ROOT/cfg['baseline'],device);self.packet=read(ROOT/cfg['weights']);self.extra=Predictor(device,self.packet['names']) if not self.packet.get('baseline_only') else None
    def apply(self,path,data):
        baseline=data.get('fusion',{})
        if baseline.get('status')!='complete':return
        scores=self.extra.analyze(path,offset=float(data.get('sampling',{}).get('start_offset_seconds',0.)))['extra_scores'] if self.extra else {}
        p=float(predict(self.packet,[{'baseline':baseline['score'],'extra_scores':scores}])[0]);cut=self.packet['threshold'];uncertain=abs(float(logit(p)-logit(cut)))<.75
        data['fusion']={**baseline,'model_id':'experiments_v7','score':p,'decision_threshold':cut,'baseline_model_score':baseline['score'],
            'prediction':'inconclusive' if uncertain else 'manipulated' if p>=cut else 'authentic','uncertainty':{**baseline.get('uncertainty',{}),'status':'uncertain' if uncertain else 'decided'}}
    def attach(self,path,data):
        self.inner.attach(path,data);self.apply(path,data)
        shifted=data.get('recheck',{}).get('result')
        if shifted is not None:self.apply(path,shifted)
        return data


def main():
    from . import predict_spatial
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--improvement-model',required=True);args,remaining=p.parse_known_args();torch.set_num_threads(1)
    pipeline=SevenPredictor(args.improvement_model);sys.argv=[sys.argv[0],*remaining];predict_spatial.main();out=Path(remaining[remaining.index('--output')+1]);video=Path(remaining[remaining.index('--video')+1]);data=read(out);pipeline.attach(video,data)
    write_json(out.with_suffix('.v7.tmp'),data);out.with_suffix('.v7.tmp').replace(out)

if __name__=='__main__':main()
