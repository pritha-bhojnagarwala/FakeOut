"""Small corrections to the immutable retained fusion, with an exact baseline option."""
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
import torch
from .campaign7_common import ROOT,RUN,BASE,manifest,read,key,status,describe
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .transfer_common import weights,metrics
from .campaign6_temporal import Temporal,score as legacy_scores

FEATURES=('legacy_joint','frozen','joint_raw','alternating','joint_aligned','augmented','consistent','mouth_pooled','mouth_tcn','mouth_pretrained_tcn')

def logit(x):
    x=np.clip(np.asarray(x,dtype='float64'),1e-12,1-1e-12);return np.log(x/(1-x))

def design(rows,names):
    base=logit([r['baseline'] for r in rows]);p=np.asarray([[np.nan if r['extra_scores'].get(name) is None else r['extra_scores'][name] for name in names] for r in rows]);mask=np.isfinite(p);available=mask.any(1)
    z=logit(np.clip(np.nan_to_num(p,nan=.5),.0001,.9999));difference=(z-base[:,None])*mask
    x=np.c_[available.astype(float),z*mask/8,difference/8,np.abs(difference)/8,mask.astype(float)]
    return x,base,available

def predict(packet,rows):
    base=np.asarray([r['baseline'] for r in rows],dtype='float64')
    if packet.get('baseline_only',False):return base.copy()
    x,z,available=design(rows,packet['names']);delta=packet['maximum_correction']*np.tanh(x@np.asarray(packet['coefficient']));delta=np.where(available,delta,0.)
    p=1/(1+np.exp(-np.clip(z+delta,-50,50)))
    return np.where(delta==0,base,p)

def scored(packet,rows):return [{**r,'score':float(p)} for r,p in zip(rows,predict(packet,rows),strict=True)]

def fit(rows,config):
    x,z,available=design(rows,config['names']);y=np.asarray([r['label'] for r in rows]);w=weights(rows);w=w/w.sum();limit=config['maximum_correction'];penalty=config['penalty']
    def loss(a):
        activation=np.tanh(x@a);delta=limit*activation;raw=z+delta;p=1/(1+np.exp(-np.clip(raw,-50,50)))
        value=np.sum(w*(np.logaddexp(0,raw)-y*raw+penalty*delta*delta))+.001*np.dot(a,a)
        grad=x.T@(w*(p-y+2*penalty*delta)*limit*(1-activation*activation))+.002*a
        return value,grad
    fitted=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-3,3)]*x.shape[1],options={'maxiter':600});assert fitted.success,fitted.message
    return {**config,'coefficient':fitted.x.tolist(),'baseline_only':False}

def prepare_legacy_scores(videos):
    out=RUN/'legacy_joint_scores.json'
    if out.exists():return read(out)
    torch.set_num_threads(2);device=torch.device('mps');model=Temporal('joint_contrastive').to(device);model.load_state_dict(torch.load(ROOT/'runs/experiments_v6/temporal/joint_contrastive/best.pt',map_location='cpu',weights_only=True)['state']);model.eval();rows=[]
    for number,v in enumerate(videos,1):
        p=ROOT/'runs/experiments_v6/features'/key(v['video_id']);r=read(p.with_suffix('.json'));assert r['video']['video_sha256']==v['video_sha256'] and digest(p.with_suffix('.npz'))==r['arrays_sha256']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:features=a['dense_features']
        result=legacy_scores(model,[{'video':v,'arrays':{'dense_features':features},'windows':r['windows']}],device)
        if result:rows.append(result[0])
        if number%200==0:status('legacy_joint_reference',completed=number,expected=len(videos))
    write_json(out,rows);return rows

def development():
    videos=[v for v in manifest()['videos'] if v['partition'] not in ('train','excluded_identity')];baseline={r['video_id']:r['score'] for r in read(RUN/'baseline/development_scores.json')};maps={}
    maps['legacy_joint']={r['video_id']:r['score'] for r in prepare_legacy_scores(videos)}
    for kind in ('frozen','joint_raw','alternating','joint_aligned','augmented','consistent'):maps[kind]={r['video_id']:r['score'] for r in read(RUN/'video'/kind/'development_scores.json')}
    for kind in ('pooled','tcn','pretrained_tcn'):maps['mouth_'+kind]={r['video_id']:r['score'] for r in read(RUN/'mouth'/kind/'development_scores.json')}
    return [{**v,'baseline':baseline.get(v['video_id']),'extra_scores':{name:values.get(v['video_id']) for name,values in maps.items()}} for v in videos]

def cut_and_checks(packet,calibration,secondary,old_cut):
    values=scored(packet,calibration);baseline=[{**r,'score':r['baseline']} for r in calibration];old=metrics(baseline,old_cut);best=None
    candidates=np.unique(np.r_[old_cut,np.asarray([r['score'] for r in values]),np.nextafter(np.asarray([r['score'] for r in values]),np.inf)])
    for cut in candidates:
        if not 0<cut<1:continue
        m=metrics(values,float(cut));checks=[]
        for d in ('FF++','Celeb-DF'):
            a=m['by_domain'].get(d,{});b=old['by_domain'].get(d,{})
            checks.append(a.get('balanced_accuracy') is not None and b.get('balanced_accuracy') is not None and a['recall']>=b['recall']-.01 and a['false_positive_rate']<=b['false_positive_rate']+.01)
        for d,b in old['by_domain'].items():
            a=m['by_domain'].get(d,{})
            if sum(r['domain']==d and r['label']==0 for r in calibration)>=20:checks.append(a.get('false_positive_rate') is not None and a['false_positive_rate']<=b['false_positive_rate']+.01)
        if all(checks):
            quality=float(np.mean([m['by_domain'][d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')]))
            if best is None or (quality,-abs(float(cut)-old_cut))>(best[0],-abs(best[1]-old_cut)):best=(quality,float(cut),m)
    cut=old_cut if best is None else best[1];after=metrics(values,cut);before_secondary=metrics([{**r,'score':r['baseline']} for r in secondary],old_cut);new_secondary=metrics(scored(packet,secondary),cut)
    checks={'operating_point_retains_recall_and_fpr':best is not None,'lower_balanced_loss':objective(values,calibration)<objective(baseline,calibration)*.99}
    for d in ('FF++','Celeb-DF'):
        n=after['by_domain'].get(d,{});o=old['by_domain'].get(d,{})
        checks[d+'_both_labels_calibrated']=n.get('balanced_accuracy') is not None and all(sum(r['domain']==d and r['label']==label for r in calibration)>=20 for label in (0,1))
        checks[d+'_ranking_retained']=n.get('roc_auc') is not None and o.get('roc_auc') is not None and n['roc_auc']>=o['roc_auc']-.005
        a=new_secondary['by_domain'].get(d,{}).get('balanced_accuracy');b=before_secondary['by_domain'].get(d,{}).get('balanced_accuracy');checks[d+'_secondary_ba_retained']=a is not None and b is not None and a>=b-.01
    for d,b in old['by_domain'].items():
        if sum(r['domain']==d and r['label']==0 for r in calibration)>=20:
            a=after['by_domain'].get(d,{});checks[d+'_genuine_false_alarm_retained']=a.get('false_positive_rate') is not None and a['false_positive_rate']<=b['false_positive_rate']+.01
        if sum(r['domain']==d and r['label']==0 for r in secondary)>=20:
            a=new_secondary['by_domain'].get(d,{}).get('false_positive_rate');b=before_secondary['by_domain'].get(d,{}).get('false_positive_rate');checks[d+'_secondary_genuine_false_alarm_retained']=a is not None and b is not None and a<=b+.01
    checks['mean_domain_ba_improved']=all(checks[d+'_both_labels_calibrated'] for d in ('FF++','Celeb-DF')) and np.mean([after['by_domain'][d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')])>np.mean([old['by_domain'][d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')])
    def selective(rows,threshold):
        decided=[r for r in rows if abs(float(logit(r['score'])-logit(threshold)))>=.75]
        errors=sum((r['score']>=threshold)!=r['label'] for r in decided)
        return {'decided':len(decided),'total':len(rows),'error_rate':errors/max(1,len(decided)),'coverage':len(decided)/max(1,len(rows))}
    old_selective=selective(baseline,old_cut);new_selective=selective(values,cut)
    checks['uncertainty_risk_retained']=new_selective['error_rate']<=old_selective['error_rate']+.005
    checks['uncertainty_coverage_retained']=new_selective['coverage']>=old_selective['coverage']-.02
    return cut,{k:bool(v) for k,v in checks.items()},{'calibration':after,'baseline_calibration':old,'secondary':new_secondary,'baseline_secondary':before_secondary,'uncertainty':{'old':old_selective,'new':new_selective}}

def main():
    from .campaign7_mouth_pretrained import main as train_pretrained_mouth
    train_pretrained_mouth()
    out=RUN/'fusion';out.mkdir(exist_ok=True)
    if (out/'selection_lock.json').exists():return
    rows=development();write_json(out/'development_scores.json',rows);usable=[r for r in rows if r['baseline'] is not None]
    fitting=[r for r in usable if r['partition']=='fusion_fit'];cal=[r for r in usable if r['partition']=='calibration'];secondary=[r for r in usable if r['partition']=='branch_selection'];old_cut=read(ROOT/'runs/improve_v4/anchored/release/weights.json')['threshold']
    video=read(RUN/'video/selection.json')['kind'];mouth=read(RUN/'mouth/final_selection.json')['kind'];families={name:[name] for name in FEATURES};families['video_plus_mouth']=[video,'mouth_'+mouth]
    configs=[{'family':name,'names':names,'maximum_correction':limit,'penalty':penalty} for name,names in families.items() for limit in (.5,1.) for penalty in (.1,.5)]
    lock_config(out/'protocol.json',{'source_sha256':digest(__file__),'data_sha256':digest(out/'development_scores.json'),'configs':configs,
        'rule':'Identity-component OOF balanced BCE with ranking retention and a zero-correction baseline. All represented calibration domains with >=20 genuine examples retain FPR within 1pp, including genuine-only domains. No calibration/audit/test ranking of hyperparameters.'})
    groups=[r['identity_component'] for r in fitting];trials=[];base_rows=[{**r,'score':r['baseline']} for r in fitting];base_loss=objective(base_rows,fitting);base_metrics=metrics(base_rows,old_cut)
    for i,config in enumerate(configs):
        path=out/f'cv_{i}.json'
        if path.exists():trial=read(path)
        else:
            oof=[]
            for a,b in GroupKFold(3).split(fitting,groups=groups):oof.extend(scored(fit([fitting[j] for j in a],config),[fitting[j] for j in b]))
            measured=metrics(oof,old_cut);retained=all(measured['by_domain'].get(d,{}).get('roc_auc') is not None and base_metrics['by_domain'].get(d,{}).get('roc_auc') is not None and measured['by_domain'][d]['roc_auc']>=base_metrics['by_domain'][d]['roc_auc']-.005 for d in ('FF++','Celeb-DF'))
            trial={'config':config,'loss':objective(oof,fitting),'ranking_retained':bool(retained)};write_json(path,trial)
        trials.append(trial);status('incremental_fusion_cv',completed=i+1,expected=len(configs))
    best=min(trials,key=lambda t:t['loss']);eligible_cv=[t for t in trials if t['ranking_retained'] and t['loss']<base_loss*.99];chosen=min(eligible_cv,key=lambda t:t['loss']) if eligible_cv else best
    research=fit(fitting,chosen['config']);cut,checks,summary=cut_and_checks(research,cal,secondary,old_cut);research['threshold']=cut;checks['cv_loss_and_ranking_improved']=bool(eligible_cv)
    eligible=all(checks.values());production=research if eligible else {'baseline_only':True,'threshold':old_cut,'names':[],'maximum_correction':0.}
    write_json(out/'candidate.json',research);write_json(out/'weights.json',production)
    report={'candidate_eligible':eligible,'selected_config':chosen['config'],'baseline_cv_loss':base_loss,'trials':trials,'checks':checks,**summary,
        'no_test_driven_selection':True,'baseline_prior_development_exposure_disclosed':True}
    write_json(out/'report.json',report);write_json(out/'selection_lock.json',{'weights_sha256':digest(out/'weights.json'),'candidate_sha256':digest(out/'candidate.json'),'report_sha256':digest(out/'report.json'),'choices_before_test':True})
    status('fusion_selected',eligible=eligible,config=chosen['config'])

if __name__=='__main__':main()
