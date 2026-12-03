"""Grouped fusion fitting with evidence quality and aligned-window summaries."""
import json
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN,SEED,initialize,status
from .improvement_ensemble import design,ensemble_predict
from .train_fusion import Gate,calibrate,threshold,PATHS
from .transfer_common import weights,metrics
from .robust_common import objective

CONFIGS=[{'name':'constant_recalibration','hidden':0,'decay':.02,'quality':False},
         {'name':'quality_gate','hidden':8,'decay':.04,'quality':True},
         {'name':'quality_gate_strong','hidden':8,'decay':.1,'quality':True},
         {'name':'small_quality_boosted','hidden':None,'quality':True}]


def scored(packet,rows):
    p,_,n,_=ensemble_predict(packet,rows)
    return [{**r,'score':float(v)} for r,v,count in zip(rows,p,n,strict=True) if count>=2]


def fit(rows,config):
    f,z,mask=design(rows,config['quality']);y=np.asarray([r['label'] for r in rows]);mass=weights(rows)
    if config['hidden'] is None:
        model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=80,l2_regularization=30,early_stopping=False,random_state=SEED)
        model.fit(f,y,sample_weight=mass)
        return {'family':'boosted','uses_quality':True,'estimator':model}
    members=[]
    for seed in (SEED,SEED+1,SEED+2):
        torch.manual_seed(seed);model=Gate(config['hidden'])
        if config['hidden']:model.layer=nn.Linear(f.shape[1],config['hidden'])
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01,weight_decay=config['decay'])
        target=torch.tensor(y,dtype=torch.float32);w=torch.from_numpy(mass)
        for epoch in range(300):
            source=rows
            if epoch%2:
                drops=torch.rand((len(rows),4)).numpy()<.15;source=[]
                for row,drop in zip(rows,drops,strict=True):
                    values=list(row['branch_scores']);available=[i for i,s in enumerate(values) if s is not None]
                    remove=[i for i in available if drop[i]][:max(0,len(available)-2)]
                    for i in remove:values[i]=None
                    source.append({**row,'branch_scores':values})
            ff,zz,mm=design(source,config['quality']);ff=torch.tensor(ff,dtype=torch.float32);zz=torch.tensor(zz,dtype=torch.float32);mm=torch.tensor(mm)
            optimizer.zero_grad(set_to_none=True)
            loss=(nn.functional.binary_cross_entropy_with_logits(model(ff,zz,mm),target,reduction='none')*w).mean()
            loss+=.02*((nn.functional.softplus(model.raw_scale)-1).square().mean()+model.offset.square().mean()+model.bias.square())
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
        packet=model.export();members.append(packet)
        model.eval()
        with torch.inference_mode():reference=model(torch.tensor(f,dtype=torch.float32),torch.tensor(z,dtype=torch.float32),torch.tensor(mask)).sigmoid().numpy()
        np.testing.assert_allclose(ensemble_predict({'family':'gate','uses_quality':config['quality'],'members':[packet]},rows)[0],reference,atol=2e-6,rtol=2e-6)
    return {'family':'gate','uses_quality':config['quality'],'members':members}


def main():
    initialize();torch.set_num_threads(1);out=RUN/'fusion';out.mkdir(exist_ok=True)
    if (out/'selection_lock.json').exists():return
    rows=json.loads((RUN/'selection/development_scores.json').read_text())
    for r in rows:
        with np.load(RUN/'features'/(digest_text(r['video_id'])+'.npz'),allow_pickle=False) as a:r['quality']=a['quality'].tolist()
    usable=[r for r in rows if sum(s is not None for s in r['branch_scores'])>=2]
    training=[r for r in usable if r['partition']=='fusion_fit'];calibration=[r for r in usable if r['partition']=='calibration']
    groups=[r['domain']+':'+r['group_id'] for r in training];trials=[]
    for i,config in enumerate(CONFIGS):
        p=out/f'cv_{i}.json'
        if p.exists():trial=json.loads(p.read_text())
        else:
            oof=[]
            for fold,(a,b) in enumerate(GroupKFold(3).split(training,groups=groups),1):
                status('fusion_cross_validation',candidate=config['name'],fold=fold)
                packet=fit([training[j] for j in a],config);oof.extend(scored(packet,[training[j] for j in b]))
                print('Improvement fusion CV',config['name'],'fold',fold,flush=True)
            grouped_loss=objective(oof,training);domain_stress={}
            for held_domain in ('FF++','Celeb-DF'):
                fitting=[r for r in training if r['domain']!=held_domain];held=[r for r in training if r['domain']==held_domain]
                if len({r['label'] for r in fitting})<2 or len({r['label'] for r in held})<2:continue
                packet=fit(fitting,config);domain_stress[held_domain]=objective(scored(packet,held),held)
                print('Improvement fusion domain holdout',config['name'],held_domain,domain_stress[held_domain],flush=True)
            value=.75*grouped_loss+.25*max(domain_stress.values()) if domain_stress else grouped_loss
            trial={'config':config,'selection_loss':value,'grouped_oof_loss':grouped_loss,'leave_domain_out_losses':domain_stress,
                   'selection_rule':'75% grouped OOF balanced BCE plus 25% worst leave-domain-out balanced BCE, all within fusion_fit only.',
                   'scores':oof};write_json(p,trial)
        trials.append(trial)
    best=min(range(len(trials)),key=lambda i:trials[i]['selection_loss']);packet=fit(training,CONFIGS[best])
    packet['calibration']=calibrate(ensemble_predict(packet,calibration)[3],calibration)
    new=scored(packet,calibration);packet['threshold']=threshold(new)
    current={'family':'current_fusion','model':json.loads((ROOT/'runs/fusion_v1/model.json').read_text())}
    baseline=scored(current,calibration);old_cut=current['model']['threshold']
    nm=metrics(new,packet['threshold']);bm=metrics(baseline,old_cut)
    checks={}
    for d in ('FF++','Celeb-DF'):
        n=nm['by_domain'].get(d,{}).get('balanced_accuracy');b=bm['by_domain'].get(d,{}).get('balanced_accuracy')
        checks[d+'_ba_retained']=n is not None and b is not None and n>=b-.01
    checks['lower_balanced_bce']=objective(new,calibration)<objective(baseline,calibration)*.99
    checks['mean_domain_ba_not_lower']=all(checks[d+'_ba_retained'] for d in ('FF++','Celeb-DF')) and np.mean([nm['by_domain'][d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')])>=np.mean([bm['by_domain'][d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')])
    checks={key:bool(value) for key,value in checks.items()}
    report={'selected_config':CONFIGS[best],'cv_losses':[t['selection_loss'] for t in trials],
        'calibration':nm,'current_fusion_calibration':bm,'threshold':packet['threshold'],'current_threshold':old_cut,
        'deployment_checks':checks,'eligible_for_deployment':all(checks.values()),
        'limitations':['Current fusion previously used parts of the old validation split. This is development evidence, not new independent confirmation.','No test result can change this decision.']}
    joblib.dump(packet,out/'model.joblib');write_json(out/'report.json',report)
    config={'format':'improved_pipeline_v4','model_id':'improve_v4','branches':json.loads((RUN/'selection/branches.json').read_text())['branches'],
        'base_bindings':{b:{'path':str(p.relative_to(ROOT)),'sha256':digest(p)} for b,p in PATHS.items()},
        'encoder':'runs/robust_v2/spatial/matched_pairs/selected.pt','encoder_sha256':digest(ROOT/'runs/robust_v2/spatial/matched_pairs/selected.pt'),
        'fusion_path':str((out/'model.joblib').relative_to(ROOT)),'fusion_sha256':digest(out/'model.joblib'),
        'threshold':packet['threshold'],'eligible_for_deployment':all(checks.values()),
        'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'src'/n for n in ('improvement_models.py','improvement_features.py','improvement_ensemble.py','improvement_motion.py','select_improvement_branches.py','train_improvement_fusion.py','improved_predictor.py','predict_improved.py','fusion.py','spatial.py','spatial_data.py','video_utils.py','face_tracking.py','improvement_policy.py')]}}
    write_json(RUN/'model.json',config)
    write_json(out/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'weights_sha256':digest(out/'model.joblib'),
        'report_sha256':digest(out/'report.json'),'protocol_sha256':digest(RUN/'protocol.json'),'test_used_for_selection':False})
    print('COMPLETE improved fusion',report,flush=True)


if __name__=='__main__':main()
