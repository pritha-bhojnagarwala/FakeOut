"""Matched sparse/dense GRUs using one selected encoder and identical video splits."""
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from .experiment5_common import ROOT,RUN,SEED,initialize,status
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .robust_common import objective,lock_config
from .transfer_common import weights


class Temporal(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(512);self.gru=nn.GRU(512,64,batch_first=True);self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(64,1))
    def forward(self,x,lengths):
        sequence,_=self.gru(self.norm(x));return self.head(sequence[torch.arange(len(x),device=x.device),lengths.to(x.device)-1]).squeeze(1)


def load_records(m):
    out=[]
    for v in m['videos']:
        p=RUN/'features'/digest_text(v['video_id']);r=json.loads(p.with_suffix('.json').read_text());assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:r['arrays']={k:a[k] for k in a.files}
        out.append(r)
    return out


def sequences(record,kind):
    a=record['arrays'][kind+'_features'];windows=record[kind+'_windows'];maximum=16 if kind=='dense' else 8
    x=[a[w+[w[-1]]*(maximum-len(w))] for w in windows]
    return np.asarray(x,dtype='float32').reshape(-1,maximum,512),[len(w) for w in windows]


class Training(Dataset):
    def __init__(self,records,kind):
        self.items=[];owners=[]
        for r in records:
            x,lengths=sequences(r,kind)
            for a,n in zip(x,lengths,strict=True):self.items.append((a,n,r['video']['label']));owners.append(r['video'])
        self.mass=weights(owners)
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        x,n,y=self.items[i];return torch.from_numpy(x),n,float(y),float(self.mass[i])


def scores(model,records,kind,device):
    model.eval();out=[]
    with torch.inference_mode():
        for r in records:
            x,lengths=sequences(r,kind)
            if not lengths:continue
            p=model(torch.from_numpy(x).to(device),torch.tensor(lengths)).sigmoid().cpu().tolist()
            out.append({**r['video'],'score':float(np.mean(p)),'window_scores':p})
    return out


def train(records,kind,device):
    out=RUN/'temporal'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    config={'kind':kind,'source_sha256':digest(__file__),'feature_config_sha256':digest(RUN/'features/config.json'),
        'epochs':16,'patience':3,'seed':SEED,'learning_rate':.0003,'fresh_optimizer':True}
    lock_config(out/'config.json',config);torch.manual_seed(SEED);model=Temporal().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.02)
    train=[r for r in records if r['video']['partition']=='train'];held=[r for r in records if r['video']['partition']=='branch_selection']
    data=Training(train,kind);history=[];best=float('inf');bad=0;start=1
    def packet(epoch):return {'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'config':config}
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert last['config']==config
        model.load_state_dict(last['state']);opt.load_state_dict(last['optimizer']);history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1
        torch.set_rng_state(last['rng']);torch.mps.set_rng_state(last['mps_rng'])
    for epoch in range(start,17):
        if bad>=3:break
        status('temporal_'+kind,epoch=epoch,windows=len(data));model.train();total=0.;count=0
        for x,n,y,w in DataLoader(data,batch_size=128,shuffle=True):
            opt.zero_grad(set_to_none=True);z=model(x.to(device),n);target=y.to(device,dtype=torch.float32)*.98+.01
            loss=(nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none')*w.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);count+=len(x)
        rows=scores(model,held,kind,device);value=objective(rows,[r['video'] for r in held]);history.append({'epoch':epoch,'train_loss':total/count,'selection_loss':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),out/'best.pt')
        else:bad+=1
        temp=out/'last.tmp';torch.save({**packet(epoch),'optimizer':opt.state_dict(),'history':history,'best':best,'bad':bad,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temp);temp.replace(out/'last.pt');write_json(out/'history.json',history)
        print('Temporal validation',kind,history[-1],flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['state']);model.cpu()
    values=scores(model,[r for r in records if r['video']['partition']!='train'],kind,torch.device('cpu'));write_json(out/'validation_scores.json',values)
    write_json(out/'selection_lock.json',{'selected_epoch':selected['epoch'],'selection_loss':best,'checkpoint_sha256':digest(out/'best.pt'),
        'validation_scores_sha256':digest(out/'validation_scores.json'),'test_used':False})


def main():
    from .experiment5_audit import ensure_audit
    ensure_audit()
    m=initialize();records=load_records(m);torch.set_num_threads(2);assert torch.backends.mps.is_available()
    for kind in ('sparse','dense'):train(records,kind,torch.device('mps'))
    write_json(RUN/'temporal/complete.json',{'state':'complete','matched_candidates':['sparse','dense']})


if __name__=='__main__':main()
