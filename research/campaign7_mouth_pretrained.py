"""Adapt the existing LRW temporal network, not just pooled frame appearances."""
import torch
from torch import nn
from torch.utils.data import DataLoader
from .campaign7_common import RUN,SEED,read,status
from .campaign7_mouth import records,Training,scores
from .mouth_speech import load_encoder,WEIGHTS
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective

class SpeechTemporal(nn.Module):
    def __init__(self):
        super().__init__();encoder=load_encoder('cpu');self.tcn=encoder.tcn;del encoder
        for p in self.tcn.parameters():p.requires_grad_(False)
        for p in self.tcn.mb_ms_tcn.network[-1].parameters():p.requires_grad_(True)
        dimension=self.tcn.tcn_output.in_features;self.tcn.tcn_output=nn.Linear(dimension,1)
    def train(self,mode=True):
        super().train(mode);self.tcn.eval();self.tcn.mb_ms_tcn.network[-1].train(mode);self.tcn.tcn_output.train(mode)
        for layer in self.tcn.modules():
            if isinstance(layer,nn.BatchNorm1d):layer.eval()
        return self
    def forward(self,x):return self.tcn(x,[29]*len(x),len(x)).squeeze(-1)

def train():
    out=RUN/'mouth/pretrained_tcn';out.mkdir(parents=True,exist_ok=True)
    if not (out/'selection_lock.json').exists():
        rows=records();training=[r for r in rows if r['video']['partition']=='train'];held=[r for r in rows if r['video']['partition']=='branch_selection'];data=Training(training)
        cfg={'source_sha256':digest(__file__),'features_sha256':digest(RUN/'mouth/features/config.json'),'lrw_sha256':digest(WEIGHTS),
            'manifest_sha256':digest(RUN/'manifest.json'),'epochs':12,'patience':3,'trainable':'Last LRW temporal block and new binary output only; all BN statistics frozen','fresh_optimizer':True}
        lock_config(out/'config.json',cfg);torch.manual_seed(SEED);torch.set_num_threads(2);device=torch.device('mps');model=SpeechTemporal().to(device)
        opt=torch.optim.AdamW([{'params':model.tcn.mb_ms_tcn.network[-1].parameters(),'lr':3e-6},{'params':model.tcn.tcn_output.parameters(),'lr':.0003}],weight_decay=.01)
        initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('tcn.tcn_output.')};best=float('inf');bad=0;history=[];start=1
        if (out/'last.pt').exists():
            p=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert p['config']==cfg;model.load_state_dict(p['state']);opt.load_state_dict(p['optimizer']);best=p['best'];bad=p['bad'];history=p['history'];start=p['epoch']+1;torch.set_rng_state(p['rng']);torch.mps.set_rng_state(p['mps_rng'])
        for epoch in range(start,13):
            if bad>=3:break
            model.train();total=0.;n=0;status('mouth_pretrained_tcn',epoch=epoch)
            for x,y,w in DataLoader(data,batch_size=32,shuffle=True):
                opt.zero_grad(set_to_none=True);target=y.to(device,dtype=torch.float32)*.98+.01;loss=(nn.functional.binary_cross_entropy_with_logits(model(x.to(device)),target,reduction='none')*w.to(device,dtype=torch.float32)).mean();assert torch.isfinite(loss)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);n+=len(x)
            value=objective(scores(model,held,device),[r['video'] for r in held]);history.append({'epoch':epoch,'train_loss':total/n,'selection_loss':value});packet={'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'config':cfg}
            if value<best:best=value;bad=0;torch.save(packet,out/'best.pt')
            else:bad+=1
            temporary=out/'last.tmp';torch.save({**packet,'optimizer':opt.state_dict(),'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temporary);temporary.replace(out/'last.pt');write_json(out/'history.json',history)
        p=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(p['state']);dev=[r for r in rows if r['video']['partition']!='train'];write_json(out/'development_scores.json',scores(model,dev,device))
        write_json(out/'controls.json',{mode:scores(model,held,device,mode) for mode in ('shuffled','repeat_first')})
        changed=[]
        for name,before in initial.items():
            if not torch.equal(before,p['state'][name]):
                assert name.startswith('tcn.mb_ms_tcn.network.3.') and not name.endswith(('running_mean','running_var','num_batches_tracked')),name
                changed.append(name)
        assert changed;write_json(out/'selection_lock.json',{'loss':best,'selected_epoch':p['epoch'],'checkpoint_sha256':digest(out/'best.pt'),'pretrained_temporal_weights_changed':changed,'earlier_blocks_and_bn_statistics_unchanged':True})
    losses={kind:read(RUN/'mouth'/kind/'selection_lock.json')['loss'] for kind in ('pooled','tcn','pretrained_tcn')}
    write_json(RUN/'mouth/final_selection.json',{'kind':min(losses,key=losses.get),'losses':losses,'selection_used_only_branch_selection':True})

def main():
    import fcntl
    out=RUN/'mouth/pretrained_tcn';out.mkdir(parents=True,exist_ok=True)
    with (out/'training.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);train()

if __name__=='__main__':main()
