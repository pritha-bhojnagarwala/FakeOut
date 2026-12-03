"""New spatial/temporal/frequency heads; fitting never sees fusion partitions."""
from collections import defaultdict
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN,ENCODER,SEED,initialize,status
from .improvement_models import BranchHead,score_record
from .robust_common import objective,lock_config
from .transfer_common import weights


def load_records(manifest):
    records=[]
    for v in manifest['videos']:
        p=RUN/'features'/digest_text(v['video_id']);r=json.loads(p.with_suffix('.json').read_text())
        assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as values:arrays={k:values[k] for k in values.files}
        records.append({**r,'arrays':arrays})
    return records


class TrainingData(Dataset):
    def __init__(self,records,kind):
        self.records=records;self.kind=kind;self.items=[]
        for i,r in enumerate(records):
            n=len(r['arrays']['features'])
            if n<3:continue
            if kind in ('gru','delta_gru'):self.items.extend((i,w) for w in r['windows'])
            elif kind=='spectrum_cnn':self.items.extend((i,j) for j in range(len(r['arrays']['spectra'])))
            else:self.items.extend((i,int(j)) for j in np.unique(np.linspace(0,n-1,min(8,n)).astype(int)))
        owners=[records[i]['video'] for i,j in self.items];self.base_mass=weights(owners);self.mass=self.base_mass.copy()
    def __len__(self):return len(self.items)
    def __getitem__(self,index):
        i,j=self.items[index];r=self.records[i];a=r['arrays']
        if self.kind in ('gru','delta_gru'):
            w=j
            if len(w)>3 and torch.rand(()).item()<.5:w=w[1:]
            x=a['features'][w+[w[-1]]*(8-len(w))];length=len(w)
        elif self.kind=='spectrum_cnn':x=a['spectra'][j].astype('float32');length=0
        else:x=a['features'][j];length=0
        if self.kind=='spectrum_cnn':
            x=x.astype('float32').copy()
            if torch.rand(()).item()<.5:x+=torch.randn(x.shape).numpy()*.03
            if torch.rand(()).item()<.2:
                row=int(torch.randint(0,31,()).item());x[:,row:row+2]=0
        return torch.from_numpy(x.copy()),length,float(r['video']['label']),float(self.mass[index]),index

    def hard_examples(self,sums,counts):
        losses=np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0);factors=np.ones(len(losses))
        categories=defaultdict(list)
        for i,r in enumerate(self.records):
            v=r['video']
            if counts[i]:categories[(v['label'],v['domain'],v['manipulation_type'] if v['label'] else 'real')].append(i)
        for ids in categories.values():
            typical=max(float(np.mean(losses[ids])),1e-6)
            factors[ids]=np.clip(.5+.5*losses[ids]/typical,.5,2.)
        values=np.asarray([factors[i] for i,j in self.items],dtype='float32')
        # Preserve the original class/domain/method mass exactly.
        strata=defaultdict(list)
        for index,(i,j) in enumerate(self.items):
            v=self.records[i]['video'];strata[(v['label'],v['domain'],v['manipulation_type'] if v['label'] else 'real')].append(index)
        for ids in strata.values():values[ids]/=np.average(values[ids],weights=self.base_mass[ids])
        self.mass=self.base_mass*values


def evaluate(model,records,device,details=False):
    rows=[]
    for r in records:
        value=score_record(model,r,device,details)
        if value is not None:rows.append({**r['video'],**value} if details else {**r['video'],'score':value})
    return rows


def train(kind,records,device):
    out=RUN/'branches'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    config={'kind':kind,'encoder_sha256':digest(ENCODER),'feature_config_sha256':digest(RUN/'features/config.json'),
        'protocol_sha256':digest(RUN/'protocol.json'),'epochs':20,'patience':3,'seed':SEED,
        'sources_sha256':{n:digest(__file__.replace('train_improvement_branches.py',n)) for n in ('train_improvement_branches.py','improvement_models.py','improvement_policy.py')},
        'optimizer_imported':False,'selection_partition':'branch_selection','learning_rate':.0003,
        'hard_examples':'Previous training-epoch video loss only; bounded factors, fixed class/domain/method mass; no validation/test mining.'}
    lock_config(out/'config.json',config)
    training=[r for r in records if r['video']['partition']=='train']
    validation=[r for r in records if r['video']['partition']=='branch_selection']
    videos=[r['video'] for r in validation];dataset=TrainingData(training,kind)
    torch.manual_seed(SEED);model=BranchHead(kind).to(device)
    if kind=='linear_anchor':
        saved=torch.load(ENCODER,map_location='cpu',weights_only=True)['model_state_dict']
        model.network.load_state_dict({'weight':saved['classifier.weight'],'bias':saved['classifier.bias']})
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.01)
    history=[];best=float('inf');bad=0;start=1
    def packet(epoch):return {'kind':kind,'epoch':epoch,'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':config}
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert last['config']==config
        model.load_state_dict(last['state']);optimizer.load_state_dict(last['optimizer']);history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1;torch.set_rng_state(last['rng']);dataset.mass=last['hard_weights'].numpy()
        if device.type=='mps' and last.get('mps_rng') is not None:torch.mps.set_rng_state(last['mps_rng'])
    for epoch in range(start,21):
        if bad>=3:break
        status('training_'+kind,epoch=epoch,training_observations=len(dataset));print('Improvement branch',kind,'epoch',epoch,'observations',len(dataset),flush=True)
        model.train();total=0;count=0;sums=np.zeros(len(training));counts=np.zeros(len(training))
        for x,lengths,y,mass,indices in DataLoader(dataset,batch_size=128,shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x.to(device),lengths)
            targets=y.to(device,dtype=torch.float32)*.98+.01
            individual=nn.functional.binary_cross_entropy_with_logits(logits,targets,reduction='none')
            loss=(individual*mass.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
            total+=float(loss.detach().cpu())*len(x);count+=len(x)
            for index,value in zip(indices.tolist(),individual.detach().cpu().tolist(),strict=True):
                owner=dataset.items[index][0];sums[owner]+=value;counts[owner]+=1
        dataset.hard_examples(sums,counts)
        rows=evaluate(model,validation,device);value=objective(rows,videos)
        history.append({'epoch':epoch,'training_loss':total/count,'branch_selection_loss':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),out/'best.pt')
        else:bad+=1
        temp=out/'last.tmp';torch.save({**packet(epoch),'optimizer':optimizer.state_dict(),'history':history,'best':best,'bad':bad,'rng':torch.get_rng_state(),
            'mps_rng':torch.mps.get_rng_state() if device.type=='mps' else None,'hard_weights':torch.from_numpy(dataset.mass)},temp);temp.replace(out/'last.pt')
        write_json(out/'history.json',history);print('Improvement branch validation',kind,history[-1],flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['state']);model=model.cpu()
    # Export CPU predictions for every reserved validation partition, without using fusion partitions to choose an epoch.
    scores=evaluate(model,[r for r in records if r['video']['partition']!='train'],torch.device('cpu'),details=True)
    write_json(out/'validation_scores.json',scores)
    write_json(out/'selection_lock.json',{'kind':kind,'selected_epoch':selected['epoch'],'checkpoint_sha256':digest(out/'best.pt'),
        'validation_scores_sha256':digest(out/'validation_scores.json'),'encoder_sha256':digest(ENCODER),
        'selection_loss':best,'fitting_partitions':['train'],'selection_partition':'branch_selection'})
    print('COMPLETE branch candidate',kind,'selected epoch',selected['epoch'],flush=True)


def main():
    manifest=initialize();assert (RUN/'features/complete.json').exists()
    torch.set_num_threads(2);assert torch.backends.mps.is_available();device=torch.device('mps')
    records=load_records(manifest)
    for kind in ('linear_anchor','small_mlp','gru','delta_gru','spectrum_cnn'):train(kind,records,device)
    write_json(RUN/'branches/complete.json',{'state':'complete','candidates':5})


if __name__=='__main__':main()
