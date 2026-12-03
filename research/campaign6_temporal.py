"""Matched appearance, differences-only and contrastive temporal comparisons."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .campaign6_common import RUN,SEED,read,status
from .campaign6_features import load_records
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .transfer_common import weights

KINDS=('appearance','delta_only','joint_contrastive')

class Temporal(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;dim=1024 if kind=='joint_contrastive' else 512
        self.norm=nn.LayerNorm(dim);self.projection=nn.Linear(dim,128);self.gru=nn.GRU(128,64,batch_first=True);self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,x,lengths,return_embedding=False):
        delta=torch.cat([torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]],dim=1)
        z=delta if self.kind=='delta_only' else torch.cat([x,delta],dim=-1) if self.kind=='joint_contrastive' else x
        sequence,_=self.gru(torch.nn.functional.gelu(self.projection(self.norm(z))));h=sequence[torch.arange(len(x),device=x.device),lengths.to(x.device)-1]
        logits=self.head(h).squeeze(-1)
        return (logits,torch.nn.functional.normalize(h,dim=-1)) if return_embedding else logits

def sequences(r):
    f=r['arrays']['dense_features'];windows=r['windows'];x=[f[w+[w[-1]]*(16-len(w))] for w in windows]
    return np.asarray(x,dtype='float32').reshape(-1,16,512),[len(w) for w in windows]

class Training(Dataset):
    def __init__(self,records):
        self.items=[];owners=[]
        for i,r in enumerate(records):
            x,lengths=sequences(r)
            for a,n in zip(x,lengths,strict=True):self.items.append((a,n,float(r['video']['label']),i));owners.append(r['video'])
        self.mass=weights(owners)
    def __len__(self):return len(self.items)
    def __getitem__(self,i):return (*self.items[i],float(self.mass[i]))

def contrastive(a,b,owners):
    z=a@b.T/.2;mask=owners[:,None]==owners[None,:];mask.fill_diagonal_(False);z=z.masked_fill(mask,-1e4)
    labels=torch.arange(len(a),device=a.device)
    return .5*(nn.functional.cross_entropy(z,labels)+nn.functional.cross_entropy(z.T,labels))

def score(model,records,device,mode='normal'):
    out=[];model.eval()
    with torch.inference_mode():
        for r in records:
            x,lengths=sequences(r)
            if not lengths:continue
            x=x.copy()
            if mode=='shuffled':
                for i,n in enumerate(lengths):x[i,:n]=x[i,np.random.default_rng(103+i).permutation(n)]
            elif mode=='repeat_first':x[:]=x[:,:1]
            p=model(torch.from_numpy(x).to(device),torch.tensor(lengths)).sigmoid().mean().cpu().item();out.append({**r['video'],'score':p})
    return out

def train(records,kind):
    out=RUN/'temporal'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    cfg={'kind':kind,'source_sha256':digest(__file__),'features_sha256':digest(RUN/'features/config.json'),'epochs':16,'patience':3,'contrastive_weight':.05 if kind=='joint_contrastive' else 0}
    lock_config(out/'config.json',cfg);torch.manual_seed(SEED);device=torch.device('mps');model=Temporal(kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.03)
    training=[r for r in records if r['video']['partition']=='train'];held=[r for r in records if r['video']['partition']=='branch_selection'];data=Training(training)
    best=float('inf');bad=0;history=[];start=1
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert last['config']==cfg
        model.load_state_dict(last['state']);opt.load_state_dict(last['optimizer']);history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1
        torch.set_rng_state(last['rng']);torch.mps.set_rng_state(last['mps_rng'])
    for epoch in range(start,17):
        if bad>=3:break
        model.train();total=0.;nobs=0;status('temporal_'+kind,epoch=epoch,windows=len(data))
        for x,n,y,owners,w in DataLoader(data,batch_size=128,shuffle=True):
            x=x.to(device);opt.zero_grad(set_to_none=True);z,h=model(x,n,True);target=y.to(device,dtype=torch.float32)*.98+.01
            loss=(nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none')*w.to(device,dtype=torch.float32)).mean()
            if kind=='joint_contrastive':
                # Independent feature perturbation preserves the observed frame order.
                second=x+torch.randn_like(x)*.01;_,h2=model(second,n,True);loss+=.05*contrastive(h,h2,owners.to(device))
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);nobs+=len(x)
        rows=score(model,held,device);value=objective(rows,[r['video'] for r in held]);history.append({'epoch':epoch,'train_loss':total/nobs,'selection_loss':value})
        packet={'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':cfg,'epoch':epoch}
        if value<best:best=value;bad=0;torch.save(packet,out/'best.pt')
        else:bad+=1
        temp=out/'last.tmp';torch.save({**packet,'optimizer':opt.state_dict(),'history':history,'best':best,'bad':bad,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temp);temp.replace(out/'last.pt');write_json(out/'history.json',history)
    packet=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(packet['state'])
    dev=[r for r in records if r['video']['partition']!='train'];write_json(out/'development_scores.json',score(model,dev,device))
    controls={mode:score(model,held,device,mode) for mode in ('shuffled','repeat_first')};write_json(out/'controls.json',controls)
    write_json(out/'selection_lock.json',{'loss':best,'selected_epoch':packet['epoch'],'checkpoint_sha256':digest(out/'best.pt')})

def main():
    torch.set_num_threads(2);records=load_records()
    for kind in KINDS:train(records,kind)
    losses={k:read(RUN/'temporal'/k/'selection_lock.json')['loss'] for k in KINDS};choice=min(losses,key=losses.get)
    write_json(RUN/'temporal/selection.json',{'kind':choice,'losses':losses});status('temporal_complete',selected=choice)

if __name__=='__main__':main()
