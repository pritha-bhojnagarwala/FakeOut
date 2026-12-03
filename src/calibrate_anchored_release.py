"""Source-group-stable operating point from two held development partitions."""
import json
import numpy as np
from sklearn.model_selection import GroupKFold
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT
from .anchored_fusion import predict
from .fusion import predict as original_predict
from .transfer_common import metrics
from .robust_common import lock_config

RUN=PARENT/'anchored/release'


def select_cut(rows,reference):
    values=np.asarray([r['score'] for r in rows]);labels=np.asarray([r['label'] for r in rows]);before=np.asarray([r['reference_score'] for r in rows])>=reference['threshold']
    subsets={}
    for part in ('branch_selection','calibration'):
        for domain in ('FF++','Celeb-DF'):
            mask=np.asarray([r['partition']==part and r['domain']==domain for r in rows]);real=mask&(labels==0);fake=mask&(labels==1)
            if real.any() and fake.any():subsets[(part,domain)]=(real,fake,.5*((~before[real]).mean()+before[fake].mean()))
    domains={d:np.asarray([r['domain']==d and r['label']==0 for r in rows]) for d in {r['domain'] for r in rows}}
    best=None;fallback=None
    for cut in sorted({0.,1.,*[float(np.nextafter(s,np.inf)) for s in values]}):
        flags=values>=cut
        if any(flags[m].mean()>.15000001 for m in domains.values() if m.any()):continue
        gains=[.5*((~flags[real]).mean()+flags[fake].mean())-baseline for real,fake,baseline in subsets.values()]
        rank=(float(min(gains)),float(np.mean(gains)),-abs(cut-.5))
        if fallback is None or rank>fallback[0]:fallback=(rank,cut)
        if min(gains)>=-.01 and (best is None or rank>best[0]):best=(rank,cut)
    assert fallback
    return (best or fallback)[1],best is not None


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'selection_lock.json').exists():return
    parent=PARENT/'anchored';model=json.loads((parent/'weights.json').read_text());reference=model['reference']
    rows=json.loads((PARENT/'selection/development_scores.json').read_text());rows=[r for r in rows if r['partition'] in ('branch_selection','calibration') and sum(v is not None for v in r['original_scores'])>=2]
    p,_,_,_=predict(model,rows);base=original_predict(reference,[r['original_scores'] for r in rows])[0]
    rows=[{**r,'score':float(a),'reference_score':float(b)} for r,a,b in zip(rows,p,base,strict=True)]
    protocol={'format':'anchored_release_v1','parent_weights_sha256':digest(parent/'weights.json'),
        'development_data_sha256':digest(PARENT/'selection/development_scores.json'),
        'reason':'Calibration-only cutoff failed the separate branch-selection validation subset despite preserving ranking. Use a maximin cutoff across both held development subsets with source-group cutoff cross-validation.',
        'fitting':'Operating point only; no branch or residual weights refitted. Fusion-fit videos excluded.',
        'test_rule':'No test records, test results or test labels read by this module.'}
    lock_config(RUN/'protocol.json',protocol)
    cut,feasible=select_cut(rows,reference);groups=[r['domain']+':'+r['group_id'] for r in rows];oof=[];cuts=[]
    for a,b in GroupKFold(3).split(rows,groups=groups):
        threshold,_=select_cut([rows[i] for i in a],reference);cuts.append(threshold)
        oof.extend({**rows[i],'score':float(rows[i]['score']>=threshold)} for i in b)
    cross=metrics(oof,.5);reference_metrics=metrics([{**r,'score':r['reference_score']} for r in rows],reference['threshold']);full=metrics(rows,cut)
    report_parent=json.loads((parent/'report.json').read_text())
    checks={'joint_validation_operating_point_feasible':feasible,
        'parent_cv_auc_retained':report_parent['deployment_checks']['cv_ranking_retained'],
        'parent_calibration_auc_retained':report_parent['deployment_checks']['calibration_ffpp_auc_retained'],
        'parent_secondary_auc_retained':report_parent['deployment_checks']['secondary_ffpp_auc_retained'],
        'crossfit_ffpp_ba_retained':cross['by_domain']['FF++']['balanced_accuracy']>=reference_metrics['by_domain']['FF++']['balanced_accuracy']-.015,
        'crossfit_transfer_not_lower':cross['by_domain']['Celeb-DF']['balanced_accuracy']>=reference_metrics['by_domain']['Celeb-DF']['balanced_accuracy']-.01,
        'joint_transfer_gain':full['by_domain']['Celeb-DF']['balanced_accuracy']>=reference_metrics['by_domain']['Celeb-DF']['balanced_accuracy']+.02}
    checks={k:bool(v) for k,v in checks.items()};model['threshold']=cut
    report={'threshold':cut,'crossfit_thresholds':cuts,'validation':full,'reference_validation':reference_metrics,'cutoff_crossfit':cross,
        'deployment_checks':checks,'eligible_for_deployment':all(checks.values()),'test_used':False}
    write_json(RUN/'weights.json',model);write_json(RUN/'report.json',report)
    config=json.loads((parent/'model.json').read_text());config.update(weights='runs/improve_v4/anchored/release/weights.json',weights_sha256=digest(RUN/'weights.json'),threshold=cut,eligible_for_deployment=all(checks.values()))
    config['sources_sha256']['src/calibrate_anchored_release.py']=digest(__file__)
    write_json(RUN/'model.json',config);write_json(RUN/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'weights_sha256':digest(RUN/'weights.json'),'protocol_sha256':digest(RUN/'protocol.json'),'report_sha256':digest(RUN/'report.json')})
    print('COMPLETE validation-stable anchored release',report,flush=True)


if __name__=='__main__':main()
