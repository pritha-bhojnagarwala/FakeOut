"""Validation-only reference-anchored correction with ranking retention checks."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT,SEED
from .anchored_fusion import design,predict
from .fusion import predict as original_predict
from .retention_fusion import predict as retention_predict
from .train_fusion import calibrate
from .train_retention_fusion import cutoff
from .transfer_common import weights,metrics
from .robust_common import objective,lock_config

RUN=PARENT/'anchored'
CONFIGS=[{'penalty':p,'maximum_correction':2.} for p in (.02,.1,.4,1.)]


def fit(rows,reference,config):
    f,offset,count=design(rows,reference);x=torch.tensor(f,dtype=torch.float32);offset=torch.tensor(offset,dtype=torch.float32)
    target=torch.tensor([r['label'] for r in rows],dtype=torch.float32);mass=torch.from_numpy(weights(rows));members=[]
    for seed in (SEED,SEED+1,SEED+2):
        torch.manual_seed(seed);layer=nn.Linear(x.shape[1],1);nn.init.normal_(layer.weight,std=.005);nn.init.zeros_(layer.bias)
        optimizer=torch.optim.AdamW(layer.parameters(),lr=.015,weight_decay=.05)
        for epoch in range(300):
            optimizer.zero_grad(set_to_none=True);delta=config['maximum_correction']*torch.tanh(layer(x).squeeze(1))
            loss=(nn.functional.binary_cross_entropy_with_logits(offset+delta,target,reduction='none')*mass).mean()+config['penalty']*(delta.square()*mass).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(layer.parameters(),3.);optimizer.step()
        members.append({'weight':layer.weight.detach()[0].tolist(),'bias':float(layer.bias.detach()[0])})
    return {'reference':reference,'members':members,'maximum_correction':config['maximum_correction']}


def scored(model,rows):
    p,n,_,_=predict(model,rows)
    return [{**r,'score':float(v)} for r,v,count in zip(rows,p,n,strict=True) if count>=2]


def main():
    RUN.mkdir(exist_ok=True);torch.set_num_threads(1)
    if (RUN/'selection_lock.json').exists():return
    rows=json.loads((PARENT/'selection/development_scores.json').read_text())
    reference=json.loads((ROOT/'runs/fusion_v1/model.json').read_text())
    rows=[r for r in rows if sum(v is not None for v in r['original_scores'])>=2]
    training=[r for r in rows if r['partition']=='fusion_fit'];calibration=[r for r in rows if r['partition']=='calibration'];secondary=[r for r in rows if r['partition']=='branch_selection']
    protocol={'format':'anchored_v1','parent_sha256':digest(PARENT/'model.json'),'reference_sha256':digest(ROOT/'runs/fusion_v1/model.json'),
        'data_sha256':digest(PARENT/'selection/development_scores.json'),'configs':CONFIGS,
        'reason':'The calibration FF++ ROC-AUC of the unanchored retaining model fell from 0.97863 to 0.96238 despite point-accuracy retention. Protect reference margins as well as a selected cutoff.',
        'selection':'Fusion-fit grouped/domain OOF loss, with FF++ OOF AUC within 0.5pp of reference. Calibration and secondary-development FF++ BA/AUC retention required.',
        'no_test_inputs':'This fitter opens no test record or test report.'}
    lock_config(RUN/'protocol.json',protocol)
    base_training=original_predict(reference,[r['original_scores'] for r in training])[0]
    base_auc=metrics([{**r,'score':float(v)} for r,v in zip(training,base_training,strict=True)],reference['threshold'])['by_domain']['FF++']['roc_auc']
    groups=[r['domain']+':'+r['group_id'] for r in training];trials=[]
    for i,config in enumerate(CONFIGS):
        path=RUN/f'cv_{i}.json'
        if path.exists():trial=json.loads(path.read_text())
        else:
            oof=[]
            for fold,(a,b) in enumerate(GroupKFold(3).split(training,groups=groups),1):
                oof.extend(scored(fit([training[j] for j in a],reference,config),[training[j] for j in b]));print('Anchored fusion',config,'fold',fold,flush=True)
            stress=[]
            for domain in ('FF++','Celeb-DF'):
                a=[r for r in training if r['domain']!=domain];b=[r for r in training if r['domain']==domain];stress.append(objective(scored(fit(a,reference,config),b),b))
            auc=metrics(oof,.5)['by_domain']['FF++']['roc_auc']
            trial={'config':config,'selection_loss':.75*objective(oof,training)+.25*max(stress),'ffpp_auc':auc,'reference_auc':base_auc,'ranking_retained':bool(auc>=base_auc-.005)};write_json(path,trial)
        trials.append(trial)
    eligible=[i for i,r in enumerate(trials) if r['ranking_retained']];best=min(eligible or range(len(trials)),key=lambda i:trials[i]['selection_loss'])
    model=fit(training,reference,CONFIGS[best]);model['calibration']=calibrate(predict(model,calibration)[3],calibration)
    def baseline(subset):
        p=original_predict(reference,[r['original_scores'] for r in subset])[0]
        return [{**r,'score':float(v)} for r,v in zip(subset,p,strict=True)]
    old=metrics(baseline(calibration),reference['threshold']);new=scored(model,calibration)
    model['threshold'],retained=cutoff(new,old['by_domain']);current=metrics(new,model['threshold'])
    held=metrics(scored(model,secondary),model['threshold']);held_old=metrics(baseline(secondary),reference['threshold'])
    checks={'cv_ranking_retained':bool(eligible),'calibration_ba_retained':retained,
        'calibration_ffpp_auc_retained':current['by_domain']['FF++']['roc_auc']>=old['by_domain']['FF++']['roc_auc']-.005,
        'secondary_ffpp_auc_retained':held['by_domain']['FF++']['roc_auc']>=held_old['by_domain']['FF++']['roc_auc']-.005,
        'secondary_ffpp_ba_retained':held['by_domain']['FF++']['balanced_accuracy']>=held_old['by_domain']['FF++']['balanced_accuracy']-.01,
        'calibration_transfer_gain':current['by_domain']['Celeb-DF']['balanced_accuracy']>=old['by_domain']['Celeb-DF']['balanced_accuracy']+.02,
        'secondary_transfer_not_lower':held['by_domain']['Celeb-DF']['balanced_accuracy']>=held_old['by_domain']['Celeb-DF']['balanced_accuracy']-.01,
        'lower_calibration_loss':objective(new,calibration)<objective(baseline(calibration),calibration)*.99}
    checks={k:bool(v) for k,v in checks.items()}
    report={'selected_config':CONFIGS[best],'cv_trials':trials,'calibration':current,'reference_calibration':old,'secondary':held,'reference_secondary':held_old,
        'deployment_checks':checks,'eligible_for_deployment':all(checks.values()),'no_test_driven_fitting_or_choices':True}
    write_json(RUN/'weights.json',model);write_json(RUN/'report.json',report)
    config={'format':'anchored_pipeline_v1','model_id':'anchored_v1','inner_model':'runs/improve_v4/retention/model.json','inner_sha256':digest(PARENT/'retention/model.json'),
        'weights':'runs/improve_v4/anchored/weights.json','weights_sha256':digest(RUN/'weights.json'),'threshold':model['threshold'],'eligible_for_deployment':all(checks.values()),
        'sources_sha256':{p:digest(ROOT/p) for p in ('src/anchored_fusion.py','src/train_anchored_fusion.py','src/predict_anchored.py')}}
    write_json(RUN/'model.json',config);write_json(RUN/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'weights_sha256':digest(RUN/'weights.json'),'protocol_sha256':digest(RUN/'protocol.json'),'report_sha256':digest(RUN/'report.json')})
    print('COMPLETE anchored fusion',report,flush=True)


if __name__=='__main__':main()
