"""Native runtime shared by stress tests, final replay and any approved release."""
import numpy as np
import cv2
from PIL import Image
import torch
from .campaign6_common import ROOT,RUN,read
from .campaign6_features import clip_model,clip_encode,residual_maps
from .campaign6_heads import Adapter,Residual
from .campaign6_temporal import Temporal,score as temporal_score
from .campaign6_fusion import predict as fusion_predict
from .experiment5_features import encode_images,storage_pixels
from .experiment5_dense import extract as dense_extract
from .improvement_observations import extract as sparse_extract
from .spatial import load_checkpoint
from .spatial_data import image_transform

def indices(n,maximum):return np.unique(np.linspace(0,max(0,n-1),min(n,maximum)).astype(int))

class Predictor:
    def __init__(self,device='cpu'):
        self.device=torch.device(device);self.spatial=read(RUN/'spatial/selection.json');self.clip_kind=read(RUN/'heads/clip_selection.json')['kind'];self.temporal_kind=read(RUN/'temporal/selection.json')['kind']
        self.encoder,_=load_checkpoint(ROOT/self.spatial['path'],self.device);self.clip,self.clip_transform=clip_model(self.device)
        if self.clip_kind=='linear':self.clip_head=read(RUN/'heads/linear/model.json')
        elif self.clip_kind=='projection':
            from .campaign6_clip_adapt import Projection,make_raw
            make_raw(self.clip);self.clip_head=Projection().to(self.device)
            self.clip_head.load_state_dict(torch.load(RUN/'heads/projection/best.pt',weights_only=True,map_location='cpu')['state']);self.clip_head.eval()
        else:
            self.clip_head=Adapter().to(self.device);self.clip_head.load_state_dict(torch.load(RUN/'heads/adapter/best.pt',weights_only=True,map_location='cpu')['state']);self.clip_head.eval()
        self.temporal=Temporal(self.temporal_kind).to(self.device);self.temporal.load_state_dict(torch.load(RUN/'temporal'/self.temporal_kind/'best.pt',map_location='cpu',weights_only=True)['state']);self.temporal.eval()
        self.residual=Residual().to(self.device);self.residual.load_state_dict(torch.load(RUN/'heads/residual/best.pt',map_location='cpu',weights_only=True)['state']);self.residual.eval()
        self.fusion=read(RUN/'fusion/weights.json');self.transform=image_transform()

    def clip_features(self,images):
        if self.clip_kind=='projection':
            from .campaign6_clip_adapt import encode_raw
            return encode_raw(self.clip,self.clip_transform,images,self.device)
        return clip_encode(self.clip,self.clip_transform,images,self.device)

    def evidence(self,pixels,dense,video=None):
        device=self.device;pixels=list(pixels);selected=[pixels[i] for i in indices(len(pixels),4)]
        stored=[storage_pixels(p) for p in selected];features=self.clip_features(stored) if stored else np.empty((0,512),dtype='float32')
        clip=None;spatial=None;residual=None
        with torch.inference_mode():
            if len(features):
                if self.clip_kind=='linear':
                    z=features.mean(0)@np.asarray(self.clip_head['coefficient'])+self.clip_head['intercept'];clip=float(1/(1+np.exp(-np.clip(z,-40,40))))
                else:clip=float(self.clip_head(torch.from_numpy(features).to(device)).sigmoid().mean().cpu())
                maps=np.asarray([residual_maps(p) for p in stored],dtype='float32').reshape(-1,4,32,32);residual=float(self.residual(torch.from_numpy(maps).to(device)).sigmoid().mean().cpu())
            if pixels:
                x=torch.stack([self.transform(Image.fromarray(pixels[i])) for i in indices(len(pixels),8)]).to(device)
                spatial=float(self.encoder(x).sigmoid().mean().cpu())
        dense_images=[p for p,payload in dense['images']];f,_,_=encode_images(self.encoder,None,dense_images,device)
        record={'video':video or {},'arrays':{'dense_features':f},'windows':dense['windows']};t=temporal_score(self.temporal,[record],device)
        temporal=t[0]['score'] if t else None
        return [spatial,clip,temporal,residual],{'sparse_faces':len(pixels),'dense_faces':len(f),'dense_attempted':dense['attempted'],
            'contiguous_windows':len(dense['windows']),'dense_frame_indices':[r['frame_index'] for r in dense['frames']]}

    def analyze(self,path,legacy=None,decoded=None,source_data=None):
        if decoded is None:
            if source_data is None:sparse=sparse_extract(path)
            else:
                from .video_utils import crop_face,preprocess_face
                pixels=[];cap=cv2.VideoCapture(str(path))
                try:
                    for f in source_data['frames']:
                        d=next((d for d in f['detections'] if d.get('selected_for_spatial') and d.get('crop_bbox_xywh')),None)
                        if d is None:continue
                        cap.set(cv2.CAP_PROP_POS_FRAMES,f['frame_index']);ok,frame=cap.read()
                        if not ok:raise ValueError('Source frame unavailable')
                        pixels.append((preprocess_face(crop_face(frame,d['crop_bbox_xywh']))*255).round().clip(0,255).astype('uint8'))
                finally:cap.release()
                sparse={'pixels':pixels}
            dense=dense_extract(path,offset=float((source_data or {}).get('sampling',{}).get('start_offset_seconds',0.)))
        else:dense,sparse=decoded
        scores,quality=self.evidence(sparse['pixels'],dense)
        row={'branch_scores':scores+(list(legacy) if legacy is not None else [None,None])}
        usable=any(row['branch_scores'][i] is not None for i in self.fusion['config']['indices'])
        p=float(fusion_predict(self.fusion,[row])[0]) if usable else None
        return {'score':p,'branch_scores':row['branch_scores'],'threshold':self.fusion['threshold'],'evidence':quality}

    def analyze_many(self,items):
        """Batch independent decoded videos; identical samples and aggregation."""
        sparse_images=[];clip_images=[];dense_images=[];layouts=[]
        for item in items:
            dense,sparse=item['decoded'];pixels=list(sparse['pixels']);a=[pixels[i] for i in indices(len(pixels),8)];b=[storage_pixels(pixels[i]) for i in indices(len(pixels),4)];d=[p for p,payload in dense['images']]
            layouts.append((len(sparse_images),len(a),len(clip_images),len(b),len(dense_images),len(d),dense,len(pixels)))
            sparse_images.extend(a);clip_images.extend(b);dense_images.extend(d)
        all_features,spatial_values,_=encode_images(self.encoder,None,sparse_images+dense_images,self.device)
        offset=len(sparse_images);clip_features=self.clip_features(clip_images) if clip_images else np.empty((0,512),dtype='float32')
        residual_values=[];adapter_values=[]
        with torch.inference_mode():
            maps=np.asarray([residual_maps(p) for p in clip_images],dtype='float32').reshape(-1,4,32,32)
            for start in range(0,len(maps),128):residual_values.extend(self.residual(torch.from_numpy(maps[start:start+128]).to(self.device)).sigmoid().cpu().tolist())
            if self.clip_kind!='linear':
                for start in range(0,len(clip_features),128):adapter_values.extend(self.clip_head(torch.from_numpy(clip_features[start:start+128]).to(self.device)).sigmoid().cpu().tolist())
        residual_values=np.asarray(residual_values,dtype='float32');windows=[];lengths=[];owners=[]
        for i,(si,ns,ci,nc,di,nd,dense,count) in enumerate(layouts):
            f=all_features[offset+di:offset+di+nd]
            for w in dense['windows']:windows.append(f[w+[w[-1]]*(16-len(w))]);lengths.append(len(w));owners.append(i)
        temporal=[[] for _ in items]
        with torch.inference_mode():
            for start in range(0,len(windows),128):
                x=torch.from_numpy(np.asarray(windows[start:start+128],dtype='float32')).to(self.device)
                values=self.temporal(x,torch.tensor(lengths[start:start+128])).sigmoid().cpu().tolist()
                for owner,p in zip(owners[start:start+128],values,strict=True):temporal[owner].append(p)
        results=[]
        for i,(item,layout) in enumerate(zip(items,layouts,strict=True)):
            si,ns,ci,nc,di,nd,dense,count=layout;spatial=float(spatial_values[si:si+ns].mean()) if ns else None;clip=None;residual=None
            if nc:
                if self.clip_kind=='linear':
                    z=clip_features[ci:ci+nc].mean(0)@np.asarray(self.clip_head['coefficient'])+self.clip_head['intercept'];clip=float(1/(1+np.exp(-np.clip(z,-40,40))))
                else:clip=float(np.mean(adapter_values[ci:ci+nc]))
                residual=float(residual_values[ci*4:(ci+nc)*4].mean())
            scores=[spatial,clip,float(np.mean(temporal[i])) if temporal[i] else None,residual]+list(item.get('legacy',[None,None]));row={'branch_scores':scores}
            usable=any(scores[j] is not None for j in self.fusion['config']['indices']);p=float(fusion_predict(self.fusion,[row])[0]) if usable else None
            results.append({'score':p,'branch_scores':scores,'threshold':self.fusion['threshold'],'evidence':{'sparse_faces':count,'dense_faces':nd,
                'dense_attempted':dense['attempted'],'contiguous_windows':len(dense['windows']),'dense_frame_indices':[r['frame_index'] for r in dense['frames']]}})
        return results

    def attach(self,path,data):
        legacy=[data['branches'][b].get('adapted_score',data['branches'][b].get('score')) for b in ('frequency','motion')]
        result=self.analyze(path,legacy,source_data=data);p=result['score'];data['fusion']={**data.get('fusion',{}),'model_id':'experiments_v6','score':p,
            'status':'complete' if p is not None else 'insufficient_evidence','decision_threshold':result['threshold'],
            'prediction':'manipulated' if p is not None and p>=result['threshold'] else 'authentic' if p is not None else 'inconclusive',
            'uncertainty':{'status':'decided' if p is not None else 'uncertain'},'score_type':'validation-selected fusion score; not a probability guarantee'}
        for i,b in [(0,'spatial'),(2,'temporal'),(3,'frequency')]:
            data['branches'][b].update(score=result['branch_scores'][i],status='complete' if result['branch_scores'][i] is not None else 'insufficient_evidence',pipeline_model_id='experiments_v6')
        data['additional_visual_evidence']={'clip_score':result['branch_scores'][1]};return data

def main():
    import argparse,json,sys
    from pathlib import Path
    from . import predict_spatial
    from .predict_experiments5 import FivePredictor
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--improvement-model',required=True);args,remaining=p.parse_known_args()
    cfg=read(args.improvement_model)
    from .full_ffpp import digest
    for path,sha in {**cfg['bindings_sha256'],**cfg['sources_sha256']}.items():assert digest(ROOT/path)==sha
    torch.set_num_threads(1);sys.argv=[sys.argv[0],*remaining];predict_spatial.main();out=Path(remaining[remaining.index('--output')+1]);video=Path(remaining[remaining.index('--video')+1]);data=read(out)
    FivePredictor(ROOT/'runs/experiments_v5/model.json').attach(video,data);model=Predictor();model.attach(video,data)
    shifted=data.get('recheck',{}).get('result')
    if shifted is not None:model.attach(video,shifted)
    temporary=out.with_suffix('.v6.tmp');temporary.write_text(json.dumps(data,allow_nan=False));temporary.replace(out)

if __name__=='__main__':main()
