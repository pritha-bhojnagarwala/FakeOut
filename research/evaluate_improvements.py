"""Frozen improvement replay; cached baseline scores and one new crop pass."""
from collections import defaultdict
import json
from pathlib import Path
import joblib
import numpy as np
from PIL import Image
import torch
from .evaluate_fusion import inventory
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .fusion import BRANCHES,predict as old_fusion_predict
from .improvement_policy import ROOT,RUN,ENCODER,status
from .improvement_observations import extract,assemble
from .improved_predictor import ImprovedPredictor
from .improvement_models import score_record
from .improvement_ensemble import ensemble_predict
from .improvement_motion import predict as motion_predict
from .select_improvement_branches import calibrated
from .recovery_common import replay_sets
from .spatial_data import image_transform
from .train_temporal import tracked_windows
from .predict_motion_shared import motion_result
from .mouth_speech import load_encoder,encode as encode_mouth
from .report_transfer import paired_interval
from .robust_common import lock_config
from .transfer_common import metrics


def ffpp_raw(v,by_id):
    base=ROOT/'data/spatial/full_local_v1';samples=by_id[v['video_id']];images=[];confidence=[]
    own=[]
    for sample in samples:
        p=Path(sample['crop_path']);p=p if p.is_absolute() else base/p;assert digest(p)==sample['crop_sha256']
        with Image.open(p) as image:images.append(np.asarray(image.convert('RGB')))
        own.append({**sample,'crop_path':str(p)});confidence.append(sample.get('detection_confidence',0))
    pre=Path(v['preprocessing_manifest']);pre=pre if pre.is_absolute() else base/pre
    windows,_=tracked_windows(ROOT,[{**v,'preprocessing_manifest':str(pre)}],own)
    frames=[{'frame_index':s['frame_index'],'timestamp_seconds_estimated':s['timestamp_seconds_estimated']} for s in samples]
    return assemble(images,confidence,v['sampled_frames'],windows,frames)


def motion_heads(split,v,paired,mouth):
    if split!='ffpp_replay':return paired[v['video_id']]['prediction']['motion_classifiers']['candidate']
    p=ROOT/'runs/final_remaining_branches_v1/features'/(digest_text(v['video_id'])+'.json');r=json.loads(p.read_text())
    assert r['video']['video_sha256']==v['video_sha256'] and digest(r['mouth_arrays'])==r['mouth_arrays_sha256']
    raw=r['motion_data']
    with np.load(r['mouth_arrays'],allow_pickle=False) as arrays:clips=arrays['clips']
    values=encode_mouth(mouth,clips,'mps') if len(clips) else []
    raw['mouth_embeddings']=[{**{k:raw['windows'][i][k] for k in ('start_seconds','end_seconds')},'features':value.tolist()} for i,value in zip(r['mouth_indices'],values,strict=True)]
    for w in raw['windows']:w['sequence']=np.asarray(w['sequence'],dtype='float32')
    return motion_result(raw,ROOT/'runs/transfer_v1/motion/model.json')['classifiers']


def measure(rows,threshold,expected):return {'metrics':metrics(rows,threshold),'covered':len(rows),'expected':expected}


def main():
    torch.set_num_threads(2);assert torch.backends.mps.is_available();device=torch.device('mps')
    out=RUN/'evaluation';out.mkdir(exist_ok=True);cache=out/'features';cache.mkdir(exist_ok=True)
    verification=json.loads((RUN/'runtime_verification.json').read_text());assert verification['passed']
    pipeline=ImprovedPredictor(RUN/'model.json');old=json.loads((ROOT/'runs/fusion_v1/model.json').read_text())
    baseline_cuts=json.loads((ROOT/'runs/fusion_v1/evaluation/selection_lock.json').read_text())['branch_thresholds']
    from .spatial import load_checkpoint
    encoder=load_checkpoint(ENCODER,device)[0] if any(b in pipeline.heads for b in ('spatial','temporal')) else None
    seal={'model_sha256':digest(RUN/'model.json'),'fusion_sha256':pipeline.config['fusion_sha256'],
          'runtime_verification_sha256':digest(RUN/'runtime_verification.json'),'evaluator_sha256':digest(__file__),
          'extractor_sha256':digest(Path(__file__).with_name('improvement_observations.py')),
          'rule':'No fitting or deployment choice from these previously examined test replays.'}
    lock_config(out/'selection_lock.json',seal)
    full=json.loads((ROOT/'data/spatial/full_local_v1/manifest.json').read_text());ff_samples=defaultdict(list)
    for s in full['samples']:
        if s['split']=='test':ff_samples[s['video_id']].append(s)
    transform=image_transform();mouth=None
    new_motion=pipeline.config['branches']['motion']['family']=='motion_partial'
    tables=[]
    for split,videos in replay_sets().items():
        destination=out/split;destination.mkdir(exist_ok=True);records=destination/'records';records.mkdir(exist_ok=True)
        if (destination/'report.json').exists():continue
        originals={r['video_id']:r for r in inventory(split,videos)};paired={}
        if split!='ffpp_replay' and new_motion:
            directory=ROOT/'runs/transfer_v1'/('final' if split=='celeb_replay' else 'external')/'records'
            paired={r['video']['video_id']:r for p in directory.glob('*.json') for r in [json.loads(p.read_text())]}
        if split=='ffpp_replay' and new_motion and mouth is None:
            mouth=load_encoder('cpu');mouth.tcn=torch.nn.Identity();mouth=mouth.to(device)
        finished=[]
        for number,v in enumerate(videos,1):
            path=records/(v['video_sha256']+'.json')
            if path.exists():r=json.loads(path.read_text());assert r['video']==v
            else:
                cp=cache/v['video_sha256'];meta=cp.with_suffix('.json');npz=cp.with_suffix('.npz')
                if meta.exists():
                    info=json.loads(meta.read_text());assert digest(npz)==info['arrays_sha256']
                    with np.load(npz,allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
                    observation={'arrays':arrays,'windows':info['windows']}
                else:
                    assert digest(v['video_path'])==v['video_sha256']
                    raw=ffpp_raw(v,ff_samples) if split=='ffpp_replay' else extract(v['video_path'])
                    features=[]
                    if encoder is not None:
                        with torch.inference_mode():
                            for start in range(0,len(raw['pixels']),64):features.append(encoder.encode(torch.stack([transform(Image.fromarray(p)) for p in raw['pixels'][start:start+64]]).to(device)).cpu().numpy())
                    arrays={'features':np.concatenate(features).astype('float32') if features else np.zeros((len(raw['pixels']),512),dtype='float32'),
                            **{k:raw[k] for k in ('spectra','spectral_ids','quality')}}
                    temp=cp.with_suffix('.tmp.npz');np.savez_compressed(temp,**arrays);temp.replace(npz)
                    write_json(meta,{'arrays_sha256':digest(npz),'windows':raw['windows'],'video_sha256':v['video_sha256']})
                    observation={'arrays':arrays,'windows':raw['windows']}
                base=originals[v['video_id']]['branch_scores'];selected=[];summaries=[];raw_motion=None
                if new_motion:
                    checks=motion_heads(split,v,paired,mouth);lookup={c['key']:c['score'] for c in checks if c['status']=='complete'}
                    vector=np.asarray([[lookup.get(k,np.nan) for k in pipeline.motion['keys']]],dtype='float32')
                    raw_motion=float(motion_predict(pipeline.motion,vector)[0]) if np.isfinite(vector).sum()>=pipeline.motion['minimum_heads'] else None
                for index,branch in enumerate(BRANCHES):
                    d=pipeline.config['branches'][branch];source=base[index];summary=[0.,0.,0.]
                    if d['family']=='head':
                        detail=score_record(pipeline.heads[branch],observation,torch.device('cpu'),details=True)
                        source=detail['score'] if detail else None;summary=detail['window_summary'] if detail else summary
                    elif d['family']=='motion_partial':source=raw_motion
                    selected.append(float(calibrated([source],d['calibration'])[0]) if source is not None else None)
                    if branch!='motion':summaries.extend(summary)
                item={'branch_scores':selected,'original_scores':base,'quality':arrays['quality'].tolist(),'window_summaries':summaries}
                p,_,count,_=ensemble_predict(pipeline.fusion,[item]);before,_,before_count,_=old_fusion_predict(old,[base])
                r={'video':v,'selected_scores':selected,'fusion_score':float(p[0]) if count[0]>=2 else None,
                   'current_fusion_score':float(before[0]) if before_count[0]>=2 else None,'original_scores':base}
                write_json(path,r)
            finished.append(r)
            if number%25==0 or number==len(videos):
                status('diagnostic_replay',split=split,completed=number,expected=len(videos));print('Improvement replay',split,number,'/',len(videos),flush=True)
        results={};scored={}
        for name,key,cut in [('fusion','fusion_score',pipeline.config['threshold']),('current_fusion','current_fusion_score',old['threshold'])]:
            rows=[{**r['video'],'score':r[key]} for r in finished if r[key] is not None];scored[name]=rows;results[name]=measure(rows,cut,len(videos))
        for index,b in enumerate(BRANCHES):
            for name,key,cut in [(b,'selected_scores',pipeline.config['branches'][b]['threshold']),('current_'+b,'original_scores',baseline_cuts[b])]:
                rows=[{**r['video'],'score':r[key][index]} for r in finished if r[key][index] is not None];results[name]=measure(rows,cut,len(videos))
        write_json(destination/'report.json',{'results':results,'fusion_comparison':paired_interval(scored['current_fusion'],scored['fusion'],old['threshold'],pipeline.config['threshold']),
            'independent_new_test':False,'selection_lock_sha256':digest(out/'selection_lock.json')})
        for name,r in results.items():
            a=r['metrics']['overall'];tables.append(f"{split} | {name} | {r['covered']}/{r['expected']} | accuracy={a['accuracy']:.4f} BA={a['balanced_accuracy']:.4f} recall={a['recall']:.4f} FPR={a['false_positive_rate']:.4f}")
        (RUN/'results.txt').write_text('\n'.join(tables)+'\n')
    write_json(out/'complete.json',{'state':'complete','model_sha256':digest(RUN/'model.json'),'test_changed_choices':False})


if __name__=='__main__':main()
