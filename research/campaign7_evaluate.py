"""Locked-model identity audit and previously examined dataset diagnostic replays."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import time
import numpy as np
import torch
from .campaign7_common import ROOT,RUN,read,manifest,status,key
from .campaign7_predict import Predictor,decode
from .campaign7_fusion import predict,logit,FEATURES
from .campaign7_stress import thresholds
from .campaign6_common import coverage_metrics
from .recovery_common import replay_sets
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .report_transfer import paired_interval


def worker(v):
    assert digest(v['video_path'])==v['video_sha256'];return decode(v['video_path'])


def summarize(values,videos,cuts):
    production=read(RUN/'fusion/weights.json');research=read(RUN/'fusion/candidate.json');oldcut=read(ROOT/'runs/improve_v4/anchored/release/weights.json')['threshold'];report={}
    old=[{**r['video'],'score':r['baseline']} for r in values if r['baseline'] is not None];report['baseline']=coverage_metrics(old,videos,oldcut)
    for name,packet in [('selected',production),('research_candidate',research)]:
        usable=[r for r in values if r['baseline'] is not None];rows=[{**r['video'],'score':float(p)} for r,p in zip(usable,predict(packet,usable),strict=True)] if usable else []
        report[name]=coverage_metrics(rows,videos,packet['threshold'])
        decided=[r for r in rows if abs(float(logit(r['score'])-logit(packet['threshold'])))>=.75];report[name]['selective']={'decided':len(decided),'expected':len(videos),'scorable':len(rows),'metrics':coverage_metrics(decided,videos,packet['threshold'])}
        report[name]['paired_baseline_difference']=paired_interval(old,rows,oldcut,packet['threshold']) if rows else None
    report['individual']={name:coverage_metrics([{**r['video'],'score':r['extra_scores'][name]} for r in values if r['extra_scores'].get(name) is not None],videos,cut) for name,cut in cuts.items()}
    # Common observations separate geometry/model quality from differing availability.
    common=[r for r in values if all(r['extra_scores'].get(k) is not None for k in ('joint_raw','joint_aligned','augmented','consistent'))]
    report['matched_video_comparison']={k:coverage_metrics([{**r['video'],'score':r['extra_scores'][k]} for r in common],[r['video'] for r in common],cuts[k]) for k in ('joint_raw','joint_aligned','augmented','consistent')}
    report['additional_flags_vs_baseline']={}
    for name,cut in cuts.items():
        paired=[r for r in values if r['baseline'] is not None and r['extra_scores'].get(name) is not None];newflags=[r for r in paired if r['baseline']<oldcut and r['extra_scores'][name]>=cut]
        report['additional_flags_vs_baseline'][name]={'paired':len(paired),'extra_fake_detected':sum(r['video']['label']==1 for r in newflags),'extra_genuine_false_flags':sum(r['video']['label']==0 for r in newflags)}
    report.update(independent_new_dataset=False,no_choices_from_results=True,unknown_is_not_correct=True);return report


def identity_audit(cuts):
    out=RUN/'evaluation/identity_audit';out.mkdir(parents=True,exist_ok=True)
    if (out/'report.json').exists():return
    rows=[r for r in read(RUN/'fusion/development_scores.json') if r['partition']=='identity_audit'];videos=[{k:v for k,v in r.items() if k not in ('baseline','extra_scores')} for r in rows]
    values=[{'video':v,'baseline':None,'extra_scores':r['extra_scores']} for v,r in zip(videos,rows,strict=True)];report=summarize(values,videos,cuts)
    report['full_fusion_withheld_due_to_inherited_training_exposure']=True;report['fresh_v7_heads_training_excludes_this_audit']=True
    report['limitations']=['These estimated-identity audit groups were already examined in v6; this is not a new blind confirmation.','The retained global fusion previously trained on these original-training groups. The frozen v6 joint GRU excluded this audit from training but was already evaluated on it; it also saw the newly reserved v7 calibration groups.','Estimated identity links may contain errors.']
    write_json(out/'records.json',values);write_json(out/'report.json',report)


def main():
    assert read(RUN/'runtime_verification.json')['passed'];cfg=read(RUN/'model.json')
    for p,sha in {**cfg['bindings_sha256'],**cfg['sources_sha256']}.items():assert digest(ROOT/p)==sha,p
    out=RUN/'evaluation';out.mkdir(exist_ok=True);cuts=thresholds();lock_config(out/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'evaluator_sha256':digest(__file__),'thresholds':cuts,'no_test_driven_changes':True})
    torch.set_num_threads(2);identity_audit(cuts);predictor=Predictor('mps')
    for split,videos in replay_sets().items():
        destination=out/split;records=destination/'records';records.mkdir(parents=True,exist_ok=True)
        if (destination/'report.json').exists():continue
        remaining=[v for v in videos if not (records/(key(v['video_id'])+'.json')).exists()];completed=len(videos)-len(remaining)
        with ProcessPoolExecutor(max_workers=4) as pool:
            iterator=iter(remaining);pending={}
            for _ in range(8):
                v=next(iterator,None)
                if v is not None:pending[pool.submit(worker,v)]=v
            while pending:
                ready=[]
                while len(ready)<min(4,len(pending)):
                    done,_=wait(set(pending)-set(ready),return_when=FIRST_COMPLETED);ready.extend(done)
                owners=[pending[f] for f in ready];start=time.monotonic();results=predictor.analyze_many([f.result() for f in ready]);seconds=time.monotonic()-start
                for future,v,result in zip(ready,owners,results,strict=True):
                    pending.pop(future);old=read(ROOT/'runs/experiments_v5/evaluation'/split/'records'/(v['video_sha256']+'.json'))
                    write_json(records/(key(v['video_id'])+'.json'),{'video':v,**result,'baseline':old['baseline'],'gpu_batch_seconds':seconds,'batch_videos':len(ready)});completed+=1
                    if completed%10==0:status('locked_diagnostic_replay',split=split,completed=completed,expected=len(videos))
                    following=next(iterator,None)
                    if following is not None:pending[pool.submit(worker,following)]=following
        values=[read(records/(key(v['video_id'])+'.json')) for v in videos];write_json(destination/'report.json',summarize(values,videos,cuts))
    write_json(out/'complete.json',{'state':'complete','all_three_diagnostic_replays':True,'audit':True,'choices_unchanged':True})

if __name__=='__main__':main()
