"""False-alarm-budget fusion, with explicit frequency removal comparisons."""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from .campaign6_common import ROOT,RUN,SEED,manifest,read,status,coverage_metrics
from .campaign6_features import load_records
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .transfer_common import weights,metrics,cutoff
from .anchored_fusion import predict as anchored_predict

NAMES=('spatial','clip','temporal','residual','legacy_frequency','legacy_motion')
CONFIGS=[{'family':family,'indices':ids,'penalty':p} for family,ids in
    [('no_frequency',[0,1,2]),('local_residual',[0,1,2,3]),('legacy_spectrum',[0,1,2,4]),('all_evidence',[0,1,2,3,4,5])] for p in (.1,1.)]

def design(rows,indices):
    scores=np.asarray([[np.nan if r['branch_scores'][i] is None else r['branch_scores'][i] for i in indices] for r in rows],dtype='float64')
    mask=np.isfinite(scores);p=np.clip(np.nan_to_num(scores,nan=.5),.0001,.9999)
    return np.c_[np.log(p/(1-p))*mask,mask.astype(float)]

def predict(packet,rows):
    x=design(rows,packet['config']['indices']);z=x@np.asarray(packet['coefficient'])+packet['intercept']
    return 1/(1+np.exp(-np.clip(z,-40,40)))

def scored(packet,rows):
    return [{**r,'score':float(p)} for r,p in zip(rows,predict(packet,rows),strict=True) if any(r['branch_scores'][i] is not None for i in packet['config']['indices'])]

def fit(rows,config):
    x=design(rows,config['indices']);y=np.array([r['label'] for r in rows]);w=weights(rows);w=w/w.sum();n=len(config['indices'])
    def loss(a):
        z=x@a[:-1]+a[-1];pen=config['penalty'];p=1/(1+np.exp(-np.clip(z,-40,40)))
        value=np.sum(w*(np.logaddexp(0,z)-y*z))+.01*pen*np.dot(a[:-1],a[:-1])
        gradient=np.r_[x.T@(w*(p-y))+.02*pen*a[:-1],np.sum(w*(p-y))]
        return value,gradient
    result=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',bounds=[(0,4)]*n+[(-4,4)]*n+[(-8,8)],options={'maxiter':1000})
    assert result.success,result.message
    return {'config':config,'coefficient':result.x[:-1].tolist(),'intercept':float(result.x[-1])}

def development():
    m=manifest();dev=[v for v in m['videos'] if v['partition'] not in ('train','excluded_identity')]
    spatial=read(RUN/'spatial/selection.json')['kind'];clip=read(RUN/'heads/clip_selection.json')['kind'];temporal=read(RUN/'temporal/selection.json')['kind']
    maps=[]
    for p in [RUN/'spatial'/spatial/'development_scores.json',RUN/'heads'/clip/'development_scores.json',RUN/'temporal'/temporal/'development_scores.json',RUN/'heads/residual/development_scores.json']:
        maps.append({r['video_id']:r['score'] for r in read(p)})
    legacy={r['video_id']:r for r in read(ROOT/'runs/improve_v4/selection/development_scores.json')}
    reference=read(ROOT/'runs/improve_v4/anchored/release/weights.json');rows=[]
    for v in dev:
        old=legacy.get(v['video_id']);base=float(anchored_predict(reference,[old])[0][0]) if old else None
        rows.append({**v,'branch_scores':[a.get(v['video_id']) for a in maps]+([old['branch_scores'][2],old['branch_scores'][3]] if old else [None,None]),'baseline':base})
    return rows

def utility(rows,cut):
    measured=metrics(rows,cut);domains=[measured['by_domain'][d] for d in ('FF++','Celeb-DF') if d in measured['by_domain'] and measured['by_domain'][d].get('balanced_accuracy') is not None]
    if not domains:return -100.
    return float(np.mean([d['recall'] for d in domains])-5*max(max(0,d['false_positive_rate']-.05) for d in domains)-.05*objective(rows,rows))

def main():
    out=RUN/'fusion';out.mkdir(exist_ok=True)
    if (out/'selection_lock.json').exists():return
    rows=development();write_json(out/'development_scores.json',rows)
    lock_config(out/'protocol.json',{'source_sha256':digest(__file__),'data_sha256':digest(out/'development_scores.json'),'configs':CONFIGS,'budget':.05,'rule':'Identity-component three-fold fusion-fit OOF recall with false-alarm excess penalty. Calibration never ranks configs.'})
    training=[r for r in rows if r['partition']=='fusion_fit'];cal=[r for r in rows if r['partition']=='calibration'];secondary=[r for r in rows if r['partition']=='branch_selection']
    groups=[r['identity_component'] for r in training];trials=[]
    for i,config in enumerate(CONFIGS):
        path=out/f'cv_{i}.json'
        if path.exists():trial=read(path)
        else:
            oof=[];folds=[]
            for a,b in GroupKFold(3).split(training,groups=groups):
                fitting=[training[j] for j in a];held=[training[j] for j in b];packet=fit(fitting,config);cut,_=cutoff(scored(packet,fitting),.05)
                values=scored(packet,held);oof.extend(values);folds.append({'threshold':cut,'utility':utility(values,cut),'metrics':metrics(values,cut)})
            # Rank cross-fitted operating points, not a cutoff chosen from held labels.
            trial={'config':config,'utility':float(np.mean([f['utility'] for f in folds])),'folds':folds,'oof':oof};write_json(path,trial)
        trials.append(trial);status('fusion_false_alarm_comparison',completed=i+1,expected=len(CONFIGS))
    variants={}
    for family in sorted({c['family'] for c in CONFIGS}):
        i=max((i for i,t in enumerate(trials) if t['config']['family']==family),key=lambda i:trials[i]['utility'])
        variant=fit(training,CONFIGS[i]);variant['threshold']=cutoff(scored(variant,cal),.05)[0];variants[family]=variant
    write_json(out/'frozen_variants.json',variants)
    best=max(range(len(trials)),key=lambda i:trials[i]['utility']);packet=variants[CONFIGS[best]['family']];cal_scores=scored(packet,cal);_,per_domain=cutoff(cal_scores,.05)
    candidate=coverage_metrics(cal_scores,cal,packet['threshold']);baseline=[{**r,'score':r['baseline']} for r in cal if r['baseline'] is not None];old_cut=read(ROOT/'runs/improve_v4/anchored/release/weights.json')['threshold'];before=coverage_metrics(baseline,cal,old_cut)
    checks={};new_domains=candidate['metrics']['by_domain'];old_domains=before['metrics']['by_domain']
    for domain in ('FF++','Celeb-DF'):
        n=new_domains.get(domain,{});o=old_domains.get(domain,{})
        checks[domain+'_both_labels_calibrated']=n.get('balanced_accuracy') is not None
        checks[domain+'_false_alarm_budget']=n.get('false_positive_rate') is not None and n['false_positive_rate']<=.05+1e-10
        checks[domain+'_ba_retained']=n.get('balanced_accuracy') is not None and o.get('balanced_accuracy') is not None and n['balanced_accuracy']>=o['balanced_accuracy']-.01
    checks['lower_balanced_loss']=candidate['loss_with_unavailable']<before['loss_with_unavailable']*.99
    checks['coverage_retained']=candidate['covered']>=before['covered']*.99
    checks['mean_domain_ba_improved']=all(checks[d+'_ba_retained'] for d in ('FF++','Celeb-DF')) and np.mean([new_domains[d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')])>np.mean([old_domains[d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')])
    # Secondary-stage FPR is a stability check, not another threshold fit.
    secondary_scores=scored(packet,secondary);secondary_m=metrics(secondary_scores,packet['threshold'])
    checks['secondary_fpr_stable']=all(secondary_m['by_domain'].get(d,{}).get('false_positive_rate',1.)<=.10 for d in ('FF++','Celeb-DF'))
    checks={k:bool(v) for k,v in checks.items()};write_json(out/'weights.json',packet)
    report={'selected_config':CONFIGS[best],'trials':[{'config':t['config'],'utility':t['utility']} for t in trials],
        'threshold':packet['threshold'],'calibration_domain_cutoffs':per_domain,'calibration':candidate,'baseline_calibration':before,'secondary':coverage_metrics(secondary_scores,secondary,packet['threshold']),
        'checks':checks,'eligible_for_deployment':all(checks.values()),'test_changed_choices':False,
        'limitations':['Missing calibration domains block deployment rather than silently weakening the policy.','Legacy frequency/motion and baseline references already used old development identities. The fresh-only variants avoid those inherited features.']}
    write_json(out/'report.json',report);write_json(out/'selection_lock.json',{'weights_sha256':digest(out/'weights.json'),'report_sha256':digest(out/'report.json'),'selected_before_audit_and_test':True})
    status('fusion_complete',eligible=report['eligible_for_deployment'],selected=CONFIGS[best])

if __name__=='__main__':main()
