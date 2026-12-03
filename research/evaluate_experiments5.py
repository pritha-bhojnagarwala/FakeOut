"""Frozen, resumable comparisons on previously examined test cohorts."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import json
from pathlib import Path
import numpy as np
import torch
from .experiment5_common import ROOT,RUN,PARENT,logit,sigmoid,status
from .experiment5_dense import extract
from .improvement_observations import extract as sparse_extract
from .experiment5_features import make_record,encode_images,storage_pixels
from .experiment5_temporal import Temporal,scores
from .experiment5_fusion import evidence,predict
from .experiment5_uncertainty import Rechecker,assess
from .select_improvement_branches import calibrated
from .recovery_common import replay_sets
from .report_transfer import paired_interval
from .transfer_common import metrics
from .full_ffpp import digest,write_json
from .robust_common import lock_config
from .experiment5_controls import controlled

FF_SAMPLES={}


def worker_init(samples):
    global FF_SAMPLES
    FF_SAMPLES=samples


def decode(v):
    assert digest(v['video_path'])==v['video_sha256']
    dense=extract(v['video_path'])
    if v['domain']=='FF++':
        from .evaluate_improvements import ffpp_raw
        sparse=ffpp_raw(v,FF_SAMPLES)
    else:sparse=sparse_extract(v['video_path'])
    return dense,sparse


def main():
    assert (RUN/'selection_lock.json').exists()
    verification=json.loads((RUN/'runtime_verification.json').read_text())
    assert verification['passed'] and verification['model_sha256']==digest(RUN/'model.json')
    cfg=json.loads((RUN/'model.json').read_text())
    for path,sha in {**cfg['bindings_sha256'],**cfg['sources_sha256']}.items():assert digest(ROOT/path)==sha,'Changed frozen dependency: '+path
    out=RUN/'evaluation';out.mkdir(exist_ok=True)
    lock_config(out/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'source_sha256':digest(__file__),
        'ffpp_sparse_helper_sha256':digest(ROOT/'src/evaluate_improvements.py'),
        'ffpp_crop_manifest_sha256':digest(ROOT/'data/spatial/full_local_v1/manifest.json'),
        'temporal_control_source_sha256':digest(ROOT/'src/experiment5_controls.py'),
        'rule':'Previously examined diagnostics only. No fitting, calibration or deployment choice from test results.'})
    model=json.loads((RUN/'fusion/weights.json').read_text());policy=json.loads((RUN/'uncertainty/policy.json').read_text());basecfg=json.loads((PARENT/'anchored/release/weights.json').read_text())
    torch.set_num_threads(2);extra=Rechecker('mps');sparse_model=Temporal().to('mps')
    candidate=json.loads((RUN/'fusion/candidate.json').read_text())
    sparse_model.load_state_dict(torch.load(RUN/'temporal/sparse/best.pt',map_location='cpu',weights_only=True)['state']);sparse_model.eval()
    tables=[];ff_samples={}
    if extra is not None:
        from collections import defaultdict
        ff_samples=defaultdict(list)
        full=json.loads((ROOT/'data/spatial/full_local_v1/manifest.json').read_text())
        for s in full['samples']:
            if s['split']=='test':ff_samples[s['video_id']].append(s)
        ff_samples=dict(ff_samples);del full
    sets=replay_sets()
    for split in ('ffpp_replay','celeb_replay','dfd_replay'):
        videos=sets[split]
        destination=out/split;records=destination/'records';records.mkdir(parents=True,exist_ok=True)
        remaining=[v for v in videos if not (records/(v['video_sha256']+'.json')).exists()]
        def consume(v,decoded=None):
            sha=v['video_sha256'];parent=json.loads((PARENT/'evaluation'/split/'records'/(sha+'.json')).read_text())
            baseline=json.loads((PARENT/'anchored/release/evaluation'/split/'records'/(sha+'.json')).read_text())['score']
            row=None;p=baseline;experimental=None;recheck={'attempted':False};new_scores=None;variants={};controls={}
            if extra is not None and baseline is not None:
                dense,sparse=decoded;images=[im for im,payload in dense['images']];arrays=make_record(extra.encoder,extra.frequency,images,dense,torch.device('mps'))
                r={'video':v,'arrays':{'dense_'+k:a for k,a in arrays.items()},'dense_windows':dense['windows'],'dense_frames':dense['frames']}
                result=scores(extra.temporal,[r],'dense',torch.device('mps'));values=result[0]['window_scores'] if result else []
                c=extra.branches['calibrations'];local,times=evidence(r,values,c['spatial']['calibration'],c['dense']['calibration'],extra.branches['frequency_calibration'])
                emb,spatial,freq=encode_images(extra.encoder,None,[storage_pixels(p) for p in sparse['pixels']],torch.device('mps'))
                spatial=float(calibrated([np.mean(spatial)],c['spatial']['calibration'])[0]) if len(spatial)>=3 else None
                kind=extra.branches['temporal_kind']
                s={'video':v,'arrays':{'sparse_features':emb},'sparse_windows':sparse['windows']};t=scores(sparse_model,[s],'sparse',torch.device('mps'))
                for name,items in [('dense',result),('sparse',t)]:
                    variants[name]=float(calibrated([items[0]['score']],c[name]['calibration'])[0]) if items else None
                for name,net,record in [('dense',extra.temporal,r),('sparse',sparse_model,s)]:
                    controls[name]={}
                    for mode in ('shuffled','repeat_first'):
                        ctl=scores(net,[controlled(record,name,mode)],name,torch.device('mps'))
                        controls[name][mode]=float(calibrated([ctl[0]['score']],c[name]['calibration'])[0]) if ctl else None
                temporal=variants[kind]
                new_scores=[spatial,temporal,float(np.mean([w[2] for w in local])) if local else None]
                row={**v,'baseline':baseline,'branch_scores':parent['selected_scores'],'new_scores':new_scores,'local':local,'times':times};p=float(predict(model,[row])[0])
                experimental=float(predict(candidate,[row])[0])
                if policy['automatic_recheck_enabled'] and abs(float(logit(p)-logit(model['threshold'])))<policy['logit_margin']:
                    shifted,raw=extra.shifted(row,v['video_path']);second=float(predict(model,[shifted])[0]);usable=bool(shifted['local']) and shifted['times']!=times
                    recheck={'attempted':True,'usable':usable,'first_score':p,'shifted_score':second}
                    if usable:p=float(sigmoid((logit(p)+logit(second))/2))
            uncertain=p is not None and policy['uncertainty_enabled'] and abs(float(logit(p)-logit(model['threshold'])))<policy['logit_margin']
            write_json(records/(sha+'.json'),{'video':v,'score':p,'baseline':baseline,'uncertain':bool(uncertain),'recheck':recheck,
                'new_branch_scores':new_scores,'old_branch_scores':parent['selected_scores'],'experimental_fusion_score':experimental,'temporal_variants':variants,'temporal_controls':controls})
        if extra is not None:
            usable=[]
            for v in remaining:
                base=json.loads((PARENT/'anchored/release/evaluation'/split/'records'/(v['video_sha256']+'.json')).read_text())['score']
                if base is None:consume(v)
                else:usable.append(v)
            remaining=usable
        if extra is None:
            for v in remaining:consume(v)
        else:
            # At most eight decoded videos are held; no unbounded frame queue.
            with ProcessPoolExecutor(max_workers=4,initializer=worker_init,initargs=(ff_samples,)) as pool:
                iterator=iter(remaining);pending={}
                for _ in range(8):
                    v=next(iterator,None)
                    if v is not None:pending[pool.submit(decode,v)]=v
                completed=len(videos)-len(remaining)
                while pending:
                    done,_=wait(pending,return_when=FIRST_COMPLETED)
                    for future in done:
                        v=pending.pop(future);consume(v,future.result());completed+=1
                        if completed%25==0:status('diagnostic_replay',split=split,completed=completed,expected=len(videos))
                        following=next(iterator,None)
                        if following is not None:pending[pool.submit(decode,following)]=following
        values=[json.loads((records/(v['video_sha256']+'.json')).read_text()) for v in videos]
        old=[{**r['video'],'score':r['baseline']} for r in values if r['baseline'] is not None];new=[{**r['video'],'score':r['score']} for r in values if r['score'] is not None]
        decided=[{**r['video'],'score':r['score']} for r in values if r['score'] is not None and not r['uncertain']]
        before=metrics(old,basecfg['threshold']);after=metrics(new,model['threshold'])
        experimental=[{**r['video'],'score':r['experimental_fusion_score']} for r in values if r['experimental_fusion_score'] is not None]
        report={'baseline':before,'forced_decision_candidate':after,'selective_decided':metrics(decided,model['threshold']),
            'experimental_fusion_not_used_for_selection':metrics(experimental,candidate['threshold']),
            'expected':len(videos),'scorable':len(new),'decided':len(decided),'uncertain':len(new)-len(decided),'unavailable':len(videos)-len(new),
            'paired_comparison':paired_interval(old,new,basecfg['threshold'],model['threshold']),'independent_new_test':False,
            'selective_warning':'Decided-only accuracy excludes uncertain cases; compare with coverage, not forced-decision accuracy alone.'}
        errors=sum((r['score']>=model['threshold'])!=r['label'] for r in decided)
        report['selective_all_inputs']={'decided_errors':errors,'decided_error_fraction_of_all_inputs':errors/len(videos),
            'unresolved_fraction_of_all_inputs':(len(videos)-len(decided))/len(videos),'decided_fraction_of_all_inputs':len(decided)/len(videos)}
        if extra is not None:
            cuts=[extra.branches['calibrations']['spatial']['threshold'],extra.branches['calibrations'][extra.branches['temporal_kind']]['threshold'],
                  json.loads((PARENT/'model.json').read_text())['branches']['frequency']['threshold']]
            report['individual_candidates']={b:metrics([{**r['video'],'score':r['new_branch_scores'][i]} for r in values if r['new_branch_scores'] is not None and r['new_branch_scores'][i] is not None],cuts[i]) for i,b in enumerate(('spatial','temporal','frequency'))}
            old_cuts=json.loads((PARENT/'model.json').read_text())['branches']
            report['individual_reference']={b:metrics([{**r['video'],'score':r['old_branch_scores'][i]} for r in values if r['old_branch_scores'][i] is not None],old_cuts[b]['threshold']) for i,b in enumerate(('spatial','temporal','frequency'))}
            report['matched_temporal_variants']={kind:metrics([{**r['video'],'score':r['temporal_variants'][kind]} for r in values if r['temporal_variants'].get(kind) is not None],extra.branches['calibrations'][kind]['threshold']) for kind in ('sparse','dense')}
            report['temporal_controls']={kind:{mode:metrics([{**r['video'],'score':r['temporal_controls'][kind][mode]} for r in values if r['temporal_controls'].get(kind,{}).get(mode) is not None],extra.branches['calibrations'][kind]['threshold']) for mode in ('shuffled','repeat_first')} for kind in ('sparse','dense')}
        write_json(destination/'report.json',report)
        for name,result in [('baseline',before),('candidate_forced',after)]:
            q=result['overall'];tables.append(f"{split} | {name} | coverage={len(new)}/{len(videos)} | accuracy={q['accuracy']*100:.2f}% BA={q['balanced_accuracy']*100:.2f}% FPR={q['false_positive_rate']*100:.2f}%")
        (RUN/'results.txt').write_text('\n'.join(tables)+'\n')
    write_json(out/'complete.json',{'state':'complete','test_changed_choices':False})
    from .report_experiments5 import main as report
    report()


if __name__=='__main__':main()
