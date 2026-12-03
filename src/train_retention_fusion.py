"""Separate validation-driven retention experiment after the first fusion veto."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT,SEED
from .retention_fusion import design,predict
from .train_fusion import calibrate
from .fusion import predict as original_predict
from .transfer_common import weights,metrics
from .robust_common import objective,lock_config

RUN=PARENT/'retention'
CONFIGS=[{'name':'retained_constant','hidden':0,'decay':.02,'quality':False},
         {'name':'retained_constant_strong','hidden':0,'decay':.1,'quality':False},
         {'name':'retained_quality_gate','hidden':4,'decay':.1,'quality':True}]


class Gate(nn.Module):
    def __init__(self,hidden,dimension):
        super().__init__();self.hidden=hidden;self.layer=nn.Linear(dimension,hidden) if hidden else None
        self.gate=nn.Linear(hidden or dimension,8);nn.init.zeros_(self.gate.bias)
        if hidden:nn.init.normal_(self.gate.weight,std=.02)
        else:nn.init.zeros_(self.gate.weight);self.gate.weight.requires_grad_(False)
        self.raw_scale=nn.Parameter(torch.full((8,),.54132485));self.offset=nn.Parameter(torch.zeros(8));self.bias=nn.Parameter(torch.zeros(()))
    def forward(self,f,z,mask):
        h=torch.tanh(self.layer(f)) if self.hidden else f;w=self.gate(h).masked_fill(~mask,-1e9).softmax(1)*mask
        return self.bias+(w*(z*nn.functional.softplus(self.raw_scale)+self.offset)).sum(1)
    def export(self):
        r={'hidden':self.hidden,'gate_weight':self.gate.weight.detach().tolist(),'gate_bias':self.gate.bias.detach().tolist(),
           'raw_scale':self.raw_scale.detach().tolist(),'offset':self.offset.detach().tolist(),'bias':float(self.bias.detach())}
        if self.hidden:r.update(hidden_weight=self.layer.weight.detach().tolist(),hidden_bias=self.layer.bias.detach().tolist())
        return r


def fit(rows,config):
    f,z,mask=design(rows,config['quality']);target=torch.tensor([r['label'] for r in rows],dtype=torch.float32);mass=torch.from_numpy(weights(rows));members=[]
    for seed in (SEED,SEED+1,SEED+2):
        torch.manual_seed(seed);model=Gate(config['hidden'],f.shape[1]);optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01,weight_decay=config['decay'])
        for epoch in range(250):
            ff,zz,mm=torch.tensor(f,dtype=torch.float32),torch.tensor(z,dtype=torch.float32),torch.tensor(mask)
            optimizer.zero_grad(set_to_none=True);loss=(nn.functional.binary_cross_entropy_with_logits(model(ff,zz,mm),target,reduction='none')*mass).mean()
            loss+=.02*((nn.functional.softplus(model.raw_scale)-1).square().mean()+model.offset.square().mean()+model.bias.square())
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
        member=model.export();members.append(member)
        with torch.inference_mode():reference=model(torch.tensor(f,dtype=torch.float32),torch.tensor(z,dtype=torch.float32),torch.tensor(mask)).sigmoid().numpy()
        np.testing.assert_allclose(predict({'members':[member],'uses_quality':config['quality']},rows)[0],reference,atol=2e-6,rtol=2e-6)
    return {'members':members,'uses_quality':config['quality']}


def scored(model,rows):
    p,_,_,count,_,_=predict(model,rows)
    return [{**r,'score':float(s)} for r,s,n in zip(rows,p,count,strict=True) if n>=2]


def cutoff(rows,reference):
    values=sorted({0.,1.,*[float(np.nextafter(r['score'],np.inf)) for r in rows]});best=None;fallback=None
    for cut in values:
        report=metrics(rows,cut);domains=report['by_domain'];real=[m['false_positive_rate'] for m in domains.values() if m['false_positive_rate'] is not None]
        if max(real)>.15000001:continue
        gains=[domains[d]['balanced_accuracy']-reference[d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')]
        rank=(float(np.mean(gains)),min(gains),-abs(cut-.5))
        if fallback is None or rank>fallback[0]:fallback=(rank,cut)
        if min(gains)>=-.01 and (best is None or rank>best[0]):best=(rank,cut)
    assert fallback
    return (best or fallback)[1],best is not None


def main():
    RUN.mkdir(exist_ok=True);torch.set_num_threads(1)
    if (RUN/'selection_lock.json').exists():return
    parent_report=json.loads((PARENT/'fusion/report.json').read_text())
    assert not parent_report['eligible_for_deployment'],'Retention extension must be justified by the parent validation veto'
    protocol={'format':'retention_v1','parent_model_sha256':digest(PARENT/'model.json'),'development_scores_sha256':digest(PARENT/'selection/development_scores.json'),
        'reason':'Parent failed FF++ calibration retention by more than 1pp. Preserve original expert signals alongside the individually selected improvements.',
        'configs':CONFIGS,'selection':'Grouped OOF plus leave-domain-out BCE on fusion_fit only. Calibration cutoff maximizes mean FF++/Celeb-DF BA under <=15% genuine FPR per domain and <=1pp domain BA regression.',
        'test_rule':'No test file is read by this training module; no parent test result used to fit or select this extension.'}
    lock_config(RUN/'protocol.json',protocol)
    rows=json.loads((PARENT/'selection/development_scores.json').read_text())
    for r in rows:
        with np.load(PARENT/'features'/(digest_text(r['video_id'])+'.npz'),allow_pickle=False) as a:r['quality']=a['quality'].tolist()
    usable=[r for r in rows if sum(a is not None or b is not None for a,b in zip(r['original_scores'],r['branch_scores'],strict=True))>=2]
    training=[r for r in usable if r['partition']=='fusion_fit'];calibration=[r for r in usable if r['partition']=='calibration']
    trials=[];groups=[r['domain']+':'+r['group_id'] for r in training]
    for i,config in enumerate(CONFIGS):
        p=RUN/f'cv_{i}.json'
        if p.exists():trial=json.loads(p.read_text())
        else:
            oof=[]
            for fold,(a,b) in enumerate(GroupKFold(3).split(training,groups=groups),1):
                model=fit([training[j] for j in a],config);oof.extend(scored(model,[training[j] for j in b]));print('Retention fusion',config['name'],'fold',fold,flush=True)
            stress=[]
            for domain in ('FF++','Celeb-DF'):
                a=[r for r in training if r['domain']!=domain];b=[r for r in training if r['domain']==domain]
                stress.append(objective(scored(fit(a,config),b),b))
            trial={'config':config,'selection_loss':.75*objective(oof,training)+.25*max(stress),'domain_stress':stress};write_json(p,trial)
        trials.append(trial)
    choice=min(range(len(trials)),key=lambda i:trials[i]['selection_loss']);model=fit(training,CONFIGS[choice])
    model['calibration']=calibrate(predict(model,calibration)[4],calibration)
    baseline=json.loads((ROOT/'runs/fusion_v1/model.json').read_text());before=original_predict(baseline,[r['original_scores'] for r in calibration])[0]
    reference=metrics([{**r,'score':float(p)} for r,p in zip(calibration,before,strict=True)],baseline['threshold'])
    new=scored(model,calibration);cut,retained=cutoff(new,reference['by_domain']);model['threshold']=cut
    eligible=retained and objective(new,calibration)<objective([{**r,'score':float(p)} for r,p in zip(calibration,before,strict=True)],calibration)*.99
    report={'selected_config':CONFIGS[choice],'cv_losses':[r['selection_loss'] for r in trials],'calibration':metrics(new,cut),'reference':reference,
        'eligible_for_deployment':bool(eligible),'branch_retention_threshold_feasible':retained,'threshold':cut,'no_test_driven_choices':True}
    write_json(RUN/'weights.json',model);write_json(RUN/'report.json',report)
    config={'format':'retention_pipeline_v1','model_id':'retention_v1','parent_model':'runs/improve_v4/model.json','parent_sha256':digest(PARENT/'model.json'),
        'weights':'runs/improve_v4/retention/weights.json','weights_sha256':digest(RUN/'weights.json'),'threshold':cut,'eligible_for_deployment':bool(eligible),
        'sources_sha256':{p:digest(ROOT/p) for p in ('src/retention_fusion.py','src/train_retention_fusion.py','src/predict_retention.py')}}
    write_json(RUN/'model.json',config);write_json(RUN/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'weights_sha256':digest(RUN/'weights.json'),'protocol_sha256':digest(RUN/'protocol.json'),'report_sha256':digest(RUN/'report.json')})
    print('COMPLETE retained-expert fusion',report,flush=True)


if __name__=='__main__':main()
