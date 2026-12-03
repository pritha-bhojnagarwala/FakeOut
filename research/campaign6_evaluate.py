"""Frozen identity audit and complete replays; never used for model decisions."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import numpy as np
import torch
from .campaign6_common import ROOT,RUN,manifest,read,status,coverage_metrics
from .campaign6_predict import Predictor
from .campaign6_fusion import predict as fusion_predict
from .campaign6_features import load_records
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .transfer_common import cutoff
from .recovery_common import replay_sets
from .experiment5_dense import extract as dense_extract
from .improvement_observations import extract as sparse_extract

FF_SAMPLES={}
def worker_init(samples):
    global FF_SAMPLES
    FF_SAMPLES=samples
def decode(v):
    assert digest(v['video_path'])==v['video_sha256']
    dense=dense_extract(v['video_path'])
    if v['domain']=='FF++':
        from .evaluate_improvements import ffpp_raw
        sparse=ffpp_raw(v,FF_SAMPLES)
    else:sparse=sparse_extract(v['video_path'])
    return dense,sparse

def branch_thresholds():
    spatial=read(RUN/'spatial/selection.json')['kind'];clip=read(RUN/'heads/clip_selection.json')['kind'];temporal=read(RUN/'temporal/selection.json')['kind']
    paths=[RUN/'spatial'/spatial/'development_scores.json',RUN/'heads'/clip/'development_scores.json',RUN/'temporal'/temporal/'development_scores.json',RUN/'heads/residual/development_scores.json']
    return [cutoff([r for r in read(p) if r['partition']=='branch_selection'],.05)[0] for p in paths]

def summarize(values,videos,threshold,variants,cuts):
    result={'selected':coverage_metrics([{**r['video'],'score':r['score']} for r in values if r['score'] is not None],videos,threshold),
        'baseline':coverage_metrics([{**r['video'],'score':r['baseline']} for r in values if r.get('baseline') is not None],videos,read(ROOT/'runs/improve_v4/anchored/release/weights.json')['threshold']),
        'baseline_at_same_validation_fpr_budget':coverage_metrics([{**r['video'],'score':r['baseline']} for r in values if r.get('baseline') is not None],videos,read(RUN/'fusion/matched_fpr_baseline.json')['threshold']),
        'individual':{},'frequency_ablations':{},'expected':len(videos),'independent_new_dataset':False,'no_choice_from_results':True}
    for i,name in enumerate(('spatial','clip','temporal','residual')):
        rows=[{**r['video'],'score':r['branch_scores'][i]} for r in values if r['branch_scores'][i] is not None];result['individual'][name]=coverage_metrics(rows,videos,cuts[i])
    for family,packet in variants.items():
        rows=[]
        for r in values:
            if any(r['branch_scores'][i] is not None for i in packet['config']['indices']):rows.append({**r['video'],'score':float(fusion_predict(packet,[r])[0])})
        result['frequency_ablations'][family]=coverage_metrics(rows,videos,packet['threshold'])
    return result

def identity_audit(predictor,variants,cuts):
    out=RUN/'evaluation/identity_audit';out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():return
    from .campaign6_fusion import development
    rows=[r for r in development() if r['partition']=='identity_audit'];values=[]
    fresh_selected=all(i<4 for i in predictor.fusion['config']['indices'])
    for row in rows:
        p=float(fusion_predict(predictor.fusion,[row])[0]) if fresh_selected and any(row['branch_scores'][i] is not None for i in predictor.fusion['config']['indices']) else None
        values.append({'video':{k:v for k,v in row.items() if k not in ('branch_scores','baseline')},'branch_scores':row['branch_scores'],'score':p,'baseline':None})
    fresh_variants={k:v for k,v in variants.items() if all(i<4 for i in v['config']['indices'])}
    videos=[r['video'] for r in values];report=summarize(values,videos,predictor.fusion['threshold'],fresh_variants,cuts)
    report['selected_fusion_independent_of_inherited_branches']=fresh_selected
    report['selected_fusion_withheld_if_inherited']=not fresh_selected
    definitions={**{'spatial_'+k:RUN/'spatial'/k/'development_scores.json' for k in ('natural','self_blend')},
        **{'clip_'+k:RUN/'heads'/k/'development_scores.json' for k in ('linear','adapter','projection')},
        **{'temporal_'+k:RUN/'temporal'/k/'development_scores.json' for k in ('appearance','delta_only','joint_contrastive')},
        'local_residual':RUN/'heads/residual/development_scores.json'}
    report['all_fresh_candidates']={}
    for name,path in definitions.items():
        scores=read(path);cut=cutoff([r for r in scores if r['partition']=='branch_selection'],.05)[0]
        audit=[r for r in scores if r['partition']=='identity_audit']
        report['all_fresh_candidates'][name]={'threshold':cut,**coverage_metrics(audit,videos,cut)}
    report['limitations']=['Audit groups were not used for this campaign’s training or choices. Legacy parent models have seen these original-training groups; inherited features are not independent references.',
        'Identity screening uses estimated embeddings and source links; human identity labels are unavailable. Report represented domains explicitly.']
    write_json(out/'records.json',values);write_json(out/'report.json',report)

def main():
    assert read(RUN/'runtime_verification.json')['passed'];assert read(RUN/'crop_split_audit.json')['passed']
    cfg=read(RUN/'model.json')
    for path,sha in {**cfg['bindings_sha256'],**cfg['sources_sha256']}.items():assert digest(ROOT/path)==sha,path
    out=RUN/'evaluation';out.mkdir(exist_ok=True);lock_config(out/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'evaluator_sha256':digest(__file__),'rule':'No choices, fitting, calibration or deployment changes from audit/test outputs.'})
    torch.set_num_threads(2);predictor=Predictor('mps');variants=read(RUN/'fusion/frozen_variants.json');cuts=branch_thresholds();identity_audit(predictor,variants,cuts)
    samples=defaultdict(list)
    for s in read(ROOT/'data/spatial/full_local_v1/manifest.json')['samples']:
        if s['split']=='test':samples[s['video_id']].append(s)
    for split,videos in replay_sets().items():
        destination=out/split;records=destination/'records';records.mkdir(parents=True,exist_ok=True)
        if (destination/'report.json').exists():continue
        remaining=[v for v in videos if not (records/(v['video_sha256']+'.json')).exists()];completed=len(videos)-len(remaining)
        with ProcessPoolExecutor(max_workers=4,initializer=worker_init,initargs=(dict(samples),)) as pool:
            iterator=iter(remaining);pending={}
            for _ in range(8):
                v=next(iterator,None)
                if v is not None:pending[pool.submit(decode,v)]=v
            while pending:
                ready=[]
                while len(ready)<min(4,len(pending)):
                    done,_=wait(set(pending)-set(ready),return_when=FIRST_COMPLETED);ready.extend(done)
                owners=[pending[future] for future in ready];previous=[read(ROOT/'runs/experiments_v5/evaluation'/split/'records'/(v['video_sha256']+'.json')) for v in owners]
                results=predictor.analyze_many([{'decoded':future.result(),'legacy':old['old_branch_scores'][2:4]} for future,old in zip(ready,previous,strict=True)])
                for future,v,old,result in zip(ready,owners,previous,results,strict=True):
                    pending.pop(future)
                    write_json(records/(v['video_sha256']+'.json'),{'video':v,**result,'baseline':old['baseline']});completed+=1
                    if completed%25==0:status('frozen_diagnostic_replay',split=split,completed=completed,expected=len(videos))
                    following=next(iterator,None)
                    if following is not None:pending[pool.submit(decode,following)]=following
        values=[read(records/(v['video_sha256']+'.json')) for v in videos];report=summarize(values,videos,predictor.fusion['threshold'],variants,cuts);write_json(destination/'report.json',report)
    write_json(out/'complete.json',{'state':'complete','identity_audit_and_three_replays_complete':True,'test_changed_choices':False})

if __name__=='__main__':main()
