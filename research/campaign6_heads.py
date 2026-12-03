"""Frozen CLIP probes, local residual learner and four omitted-method fits."""
from collections import defaultdict
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .campaign6_common import ROOT,RUN,SEED,METHODS,manifest,read,status,coverage_metrics
from .campaign6_features import load_records
from .full_ffpp import digest,write_json
from .robust_common import objective,lock_config
from .transfer_common import weights,cutoff

class Adapter(nn.Module):
    def __init__(self):super().__init__();self.net=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,64),nn.GELU(),nn.Dropout(.3),nn.Linear(64,1))
    def forward(self,x):return self.net(x).squeeze(-1)

class Residual(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(4,16,3,padding=1),nn.GroupNorm(4,16),nn.GELU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.GELU(),
            nn.Conv2d(32,32,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def mean_clip(records):
    rows=[];features=[]
    for r in records:
        if len(r['arrays']['clip']):rows.append(r['video']);features.append(r['arrays']['clip'].mean(0))
    return rows,np.asarray(features,dtype='float32').reshape(-1,512)

def logistic_fit(records,c):
    rows,x=mean_clip(records);model=LogisticRegression(C=c,max_iter=1500,random_state=SEED)
    model.fit(x,[v['label'] for v in rows],sample_weight=weights(rows))
    return {'coefficient':model.coef_[0].tolist(),'intercept':float(model.intercept_[0]),'C':c}

def logistic_scores(packet,records):
    rows,x=mean_clip(records);z=x@np.asarray(packet['coefficient'])+packet['intercept'];p=1/(1+np.exp(-np.clip(z,-40,40)))
    return [{**v,'score':float(p)} for v,p in zip(rows,p,strict=True)]

class Training(Dataset):
    def __init__(self,records,kind):
        self.items=[];owners=[]
        for r in records:
            a=r['arrays']['clip'] if kind=='adapter' else r['arrays']['residual'].reshape(-1,4,32,32)
            for x in a:self.items.append((x,r['video']['label']));owners.append(r['video'])
        self.mass=weights(owners)
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        x,y=self.items[i];return np.asarray(x,dtype='float32'),float(y),float(self.mass[i])

def neural_scores(model,records,kind,device):
    result=[];model.eval()
    with torch.inference_mode():
        for r in records:
            a=r['arrays']['clip'] if kind=='adapter' else r['arrays']['residual'].reshape(-1,4,32,32)
            if not len(a):continue
            p=model(torch.from_numpy(a.astype('float32')).to(device)).sigmoid().mean().cpu().item()
            result.append({**r['video'],'score':p})
    return result

def train_neural(records,kind):
    out=RUN/'heads'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    cfg={'kind':kind,'source_sha256':digest(__file__),'features_sha256':digest(RUN/'features/config.json'),'epochs':20,'patience':4,'fresh_optimizer':True}
    lock_config(out/'config.json',cfg);torch.manual_seed(SEED);device=torch.device('mps');model=(Adapter() if kind=='adapter' else Residual()).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.03)
    train=[r for r in records if r['video']['partition']=='train'];held=[r for r in records if r['video']['partition']=='branch_selection'];data=Training(train,kind)
    best=float('inf');bad=0;history=[];start=1
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert last['config']==cfg
        model.load_state_dict(last['state']);opt.load_state_dict(last['optimizer']);history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1
        torch.set_rng_state(last['rng']);torch.mps.set_rng_state(last['mps_rng'])
    for epoch in range(start,21):
        if bad>=4:break
        model.train();total=0.;n=0;status('head_'+kind,epoch=epoch)
        for x,y,w in DataLoader(data,batch_size=128,shuffle=True):
            opt.zero_grad(set_to_none=True);z=model(x.to(device));target=y.to(device,dtype=torch.float32)*.98+.01
            loss=(nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none')*w.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);n+=len(x)
        rows=neural_scores(model,held,kind,device);value=objective(rows,[r['video'] for r in held]);history.append({'epoch':epoch,'train_loss':total/n,'selection_loss':value})
        packet={'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':cfg,'epoch':epoch}
        if value<best:best=value;bad=0;torch.save(packet,out/'best.pt')
        else:bad+=1
        temp=out/'last.tmp';torch.save({**packet,'optimizer':opt.state_dict(),'history':history,'best':best,'bad':bad,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temp);temp.replace(out/'last.pt');write_json(out/'history.json',history)
    packet=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(packet['state'])
    rows=neural_scores(model,[r for r in records if r['video']['partition']!='train'],kind,device)
    write_json(out/'development_scores.json',rows);write_json(out/'selection_lock.json',{'selected_epoch':packet['epoch'],'loss':best,'checkpoint_sha256':digest(out/'best.pt')})

def main():
    from .campaign6_clip_adapt import main as projection_adaptation
    projection_adaptation()
    torch.set_num_threads(2);records=load_records();out=RUN/'heads';out.mkdir(exist_ok=True)
    training=[r for r in records if r['video']['partition']=='train'];held=[r for r in records if r['video']['partition']=='branch_selection']
    if not (out/'linear/selection_lock.json').exists():
        trials=[]
        for c in (.1,1.,10.):
            packet=logistic_fit(training,c);rows=logistic_scores(packet,held);trials.append({'packet':packet,'loss':objective(rows,[r['video'] for r in held])})
        best=min(trials,key=lambda t:t['loss']);p=out/'linear';p.mkdir(exist_ok=True);write_json(p/'model.json',best['packet'])
        write_json(p/'development_scores.json',logistic_scores(best['packet'],[r for r in records if r['video']['partition']!='train']))
        write_json(p/'selection_lock.json',{'loss':best['loss'],'C':best['packet']['C'],'candidates':[{k:v for k,v in t.items() if k!='packet'} for t in trials]})
    for kind in ('adapter','residual'):train_neural(records,kind)
    options={kind:read(out/kind/'selection_lock.json')['loss'] for kind in ('linear','adapter','projection')};chosen=min(options,key=options.get)
    write_json(out/'clip_selection.json',{'kind':chosen,'losses':options,'encoder_frozen':chosen!='projection','adapter_updates_encoder':chosen=='projection'})
    reports={}
    for method in METHODS:
        fitting=[r for r in training if r['video']['domain']=='FF++' and r['video']['manipulation_type']!=method]
        selection=[r for r in held if r['video']['domain']=='FF++' and r['video']['manipulation_type']!=method]
        candidates=[]
        for c in (.1,1.,10.):
            candidate=logistic_fit(fitting,c);values=logistic_scores(candidate,selection)
            candidates.append((objective(values,[r['video'] for r in selection]),candidate,values))
        _,packet,cal=min(candidates,key=lambda item:item[0]);cut,_=cutoff(cal,.05)
        testing=[r for r in held if r['video']['domain']=='FF++' and (r['video']['label']==0 or r['video']['manipulation_type']==method)]
        rows=logistic_scores(packet,testing);reports[method]={'model':packet,'threshold':cut,'metrics':coverage_metrics(rows,[r['video'] for r in testing],cut),
            'train_methods':sorted({r['video']['manipulation_type'] for r in fitting if r['video']['label']}),'omitted_method_used_for_fit_or_cutoff':False}
    write_json(out/'manipulation_holdouts.json',{'reports':reports,'scope':'Fresh linear CLIP probes with each omitted method excluded from fitting, hyperparameter selection and cutoff fitting. Same source/estimated identity separation. Not an independent dataset.'})
    status('clip_residual_and_method_holdouts_complete',clip=chosen)

if __name__=='__main__':main()
