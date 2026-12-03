"""Whole-source corruption and controlled crop jitter; diagnostics cannot select models."""
from collections import defaultdict
from pathlib import Path
import tempfile,time
import cv2
import numpy as np
import torch
from .campaign7_common import ROOT,RUN,read,manifest,key,status
from .campaign7_predict import Predictor,decode
from .campaign7_clips import cooked,register,longest_valid
from .campaign6_stress import VARIANTS,transcode
from .campaign6_common import coverage_metrics
from .transfer_common import cutoff
from .full_ffpp import digest,write_json
from .robust_common import lock_config


def chosen_videos():
    strata=defaultdict(list)
    for v in manifest()['videos']:
        if v['partition']=='branch_selection':strata[(v['domain'],v['label'],v['manipulation_type'])].append(v)
    result=[]
    for category,values in sorted(strata.items()):result.extend(sorted(values,key=lambda v:key('v7stress'+v['video_id']))[:4 if category[0]=='FF++' and category[1] else 8])
    return result


def thresholds():
    definitions={**{k:RUN/'video'/k/'development_scores.json' for k in ('frozen','joint_raw','alternating','joint_aligned','augmented','consistent')},
        **{'mouth_'+k:RUN/'mouth'/k/'development_scores.json' for k in ('pooled','tcn','pretrained_tcn')},'legacy_joint':RUN/'legacy_joint_scores.json'}
    return {k:cutoff([r for r in read(p) if r['partition']=='branch_selection'],.05)[0] for k,p in definitions.items()}


def landmark_geometry(pixels):
    from . import campaign7_clips as c
    if c.DETECTOR is None:c.worker_init()
    values=[]
    for image in pixels:
        _,faces=c.DETECTOR.detect(image[:,:,::-1].copy())
        if faces is None:continue
        f=max(faces,key=lambda f:float(f[2]*f[3]));eyes=f[4:8].reshape(2,2);eyes=eyes[np.argsort(eyes[:,0])];difference=eyes[1]-eyes[0]
        values.append([*eyes.mean(0),np.linalg.norm(difference),np.degrees(np.arctan2(difference[1],difference[0]))])
    a=np.asarray(values);return {'detected':len(values),'std_center_xy_eye_distance_roll':a.std(0).tolist() if len(a)>1 else None}


def main():
    out=RUN/'stress';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    chosen=chosen_videos();jitter_ids={chosen[int(i)]['video_id'] for i in np.linspace(0,len(chosen)-1,min(12,len(chosen))).astype(int)};cuts=thresholds();lock_config(out/'protocol.json',{'source_sha256':digest(__file__),'fusion_selection_sha256':digest(RUN/'fusion/selection_lock.json'),
        'videos':[v['video_id'] for v in chosen],'jitter_video_ids':sorted(jitter_ids),'variants':VARIANTS,'jitter':'Deterministic independent +/-4-pixel crop translations and +/-3% zoom; no label inputs',
        'choices_frozen':True,'no_model_or_cutoff_changes_from_stress':True})
    torch.set_num_threads(2);cv2.setNumThreads(1);predictor=Predictor('mps');records=[];jitter=[]
    for i,v in enumerate(chosen,1):
        assert digest(v['video_path'])==v['video_sha256']
        for variant in VARIANTS:
            p=out/(key(v['video_id']+variant)+'.json')
            if p.exists():r=read(p)
            else:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    path=Path(v['video_path'])
                    if variant!='clean':path=Path(temp)/'encoded.mp4';transcode(v['video_path'],path,variant)
                    start=time.monotonic();decoded=decode(path);result=predictor.analyze(decoded=decoded)
                    r={'video':v,'variant':variant,**result,'seconds':time.monotonic()-start,'input_sha256':digest(path)};write_json(p,r)
            records.append(r)
        if v['video_id'] in jitter_ids:
            p=out/(key(v['video_id']+'jitter')+'.json')
            if p.exists():j=read(p)
            else:
                decoded=decode(v['video_path'],mouth=False);raw=decoded['raw'];rng=np.random.default_rng(731+i);pixels=[]
                for image,_ in raw['images']:
                    s=rng.uniform(.97,1.03);dx,dy=rng.uniform(-4,4,2);m=np.array([[s,0,112*(1-s)+dx],[0,s,112*(1-s)+dy]],dtype='float32');pixels.append(cv2.warpAffine(image,m,(224,224),borderMode=cv2.BORDER_REFLECT_101))
                perturbed={**raw,'images':[(p,None) for p in pixels]};arrays,meta=cooked(perturbed);valid=[a and b for a,b in zip(decoded['meta']['registration_valid'],meta['registration_valid'],strict=True)];common=[longest_valid(w,valid) for w in raw['windows']];common=[w for w in common if w];original=predictor.video_scores(decoded['arrays'],{**decoded['meta'],'windows':common});scores=predictor.video_scores(arrays,{**meta,'windows':common});registered=[register(p)[0] for p in pixels];registered=[p for p in registered if p is not None]
                j={'video':v,'original':original,'perturbed':scores,'paired_observation_windows':common,'matched_windows_before':len(decoded['meta']['windows']),'matched_windows_after':len(meta['windows']),
                    'jittered_geometry':landmark_geometry(pixels),'registered_geometry_redetected':landmark_geometry(registered)};write_json(p,j)
            jitter.append(j)
        status('source_video_stress',completed=i,expected=len(chosen))
    variants={}
    for variant in VARIANTS:
        rows=[r for r in records if r['variant']==variant];variants[variant]={'branches':{name:coverage_metrics([{**r['video'],'score':r['extra_scores'][name]} for r in rows if r['extra_scores'].get(name) is not None],chosen,cut) for name,cut in cuts.items()},'evidence':[r['evidence'] for r in rows]}
    sensitivity={}
    for name in predictor.models:
        paired=[r for r in jitter if r['original'].get(name) is not None and r['perturbed'].get(name) is not None]
        sensitivity[name]={'paired_videos':len(paired),'mean_absolute_score_change':float(np.mean([abs(r['original'][name]-r['perturbed'][name]) for r in paired])) if paired else None}
    write_json(out/'report.json',{'variants':variants,'jitter':jitter,'jitter_score_sensitivity':sensitivity,'thresholds':cuts,'no_selection_from_these_results':True,
        'limitations':['Crop jitter is a controlled diagnostic, not new independent accuracy evidence.','Mouth inputs below 23 native Hz abstain; no interpolation to create speech observations.']})
    write_json(out/'complete.json',{'state':'complete','report_sha256':digest(out/'report.json')})

if __name__=='__main__':main()
