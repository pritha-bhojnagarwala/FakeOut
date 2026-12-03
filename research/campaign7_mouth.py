"""Ordered LRW mouth features: pooled controls versus a fresh temporal head."""
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.linear_model import LogisticRegression
from .campaign7_common import ROOT,RUN,SEED,manifest,read,key,status
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .mouth_speech import WEIGHTS,load_encoder
from .extract_motion_upgrade import digest_text
from .video_utils import get_video_info
from .transfer_common import weights,pool

def eligible(window,native_fps):
    span=window['end_seconds']-window['start_seconds'];n=window['samples']
    if not window.get('primary_track',False) or native_fps<23 or span<=0 or (n-1)/span<23:return False
    if native_fps<=25.00001:
        expected=round(window['end_seconds']*native_fps)-round(window['start_seconds']*native_fps)+1
    else:
        expected=int(np.floor(window['end_seconds']/.04+1e-5)-np.floor(window['start_seconds']/.04+1e-5)+1)
    return n==expected

def choose_clips(record,arrays,native_fps):
    candidates=[i for i,w in enumerate(record['motion']['windows']) if eligible(w,native_fps) and arrays[f'mouth_{i}'].shape==(29,96,96)]
    chosen=[candidates[i] for i in np.unique(np.linspace(0,len(candidates)-1,min(3,len(candidates))).astype(int))] if candidates else []
    return chosen,[arrays[f'mouth_{i}'] for i in chosen]

def encode_sequences(model,clips,device):
    if not len(clips):return np.empty((0,29,512),dtype='float16')
    values=(np.asarray(clips,dtype='float32')[:,:,4:92,4:92]/255.-.421)/.165
    with torch.inference_mode():features=model(torch.from_numpy(values[:,None]).to(device),[29]*len(values)).half().cpu().numpy()
    assert features.shape==(len(clips),29,512) and np.isfinite(features).all()
    return features

def prepare():
    out=RUN/'mouth/features';out.mkdir(parents=True,exist_ok=True)
    lock_config(out/'config.json',{'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),'lrw_sha256':digest(WEIGHTS),
        'eligibility':'Dominant track, native >=23 Hz, 29 real crops, no missing observations within the cached parent window according to its nominal-FPS sampling grid.',
        'storage':'float16 frame features, mirrored at runtime','limitations':'Old mouth crop alignment differs from upstream 68-landmark LipForensics. Source timestamps use frame index / nominal FPS, not VFR presentation times.'})
    model=load_encoder('cpu');model.tcn=nn.Identity();device=torch.device('mps');model=model.to(device)
    videos=[v for v in manifest()['videos'] if v['partition']!='excluded_identity']
    for number,v in enumerate(videos,1):
        p=out/key(v['video_id']);meta=p.with_suffix('.json')
        if meta.exists():assert read(meta)['video']==v and digest(p.with_suffix('.npz'))==read(meta)['arrays_sha256'];continue
        source=ROOT/'runs/robust_v2/features'/(digest_text(v['video_id'])+'.json');record=read(source);assert record['video']['video_sha256']==v['video_sha256'] and digest(record['arrays_path'])==record['arrays_sha256']
        native=get_video_info(v['video_path'])['fps']
        with np.load(record['arrays_path'],allow_pickle=False) as arrays:ids,clips=choose_clips(record,arrays,native)
        values=encode_sequences(model,clips,device);temporary=p.with_suffix('.tmp.npz');np.savez_compressed(temporary,features=values);temporary.replace(p.with_suffix('.npz'))
        write_json(meta,{'video':v,'windows':[{k:record['motion']['windows'][i][k] for k in ('start_seconds','end_seconds','track_id')} for i in ids],
            'native_fps':native,'arrays_sha256':digest(p.with_suffix('.npz')),'source_arrays_sha256':record['arrays_sha256']})
        if number%50==0:status('ordered_mouth_features',completed=number,expected=len(videos))
    write_json(out/'complete.json',{'state':'complete','videos':len(videos)})

def records():
    result=[]
    for v in manifest()['videos']:
        if v['partition']=='excluded_identity':continue
        p=RUN/'mouth/features'/key(v['video_id']);r=read(p.with_suffix('.json'));assert r['video']==v and digest(p.with_suffix('.npz'))==r['arrays_sha256']
        with np.load(p.with_suffix('.npz'),allow_pickle=False) as a:r['features']=a['features'].astype('float32')
        result.append(r)
    return result

class MouthHead(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='pooled':self.net=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
        else:
            self.temporal=nn.Sequential(nn.Conv1d(512,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),nn.Dropout(.2),
                nn.Conv1d(64,64,3,padding=2,dilation=2),nn.GroupNorm(8,64),nn.GELU(),nn.Conv1d(64,64,3,padding=4,dilation=4),nn.GELU())
            self.net=nn.Sequential(nn.Dropout(.2),nn.Linear(128,1))
    def forward(self,x):
        if self.kind=='pooled':z=torch.cat([x.mean(1),x.std(1,unbiased=False)],dim=1)
        else:
            f=self.temporal(x.transpose(1,2));z=torch.cat([f.mean(2),f.amax(2)],dim=1)
        return self.net(z).squeeze(-1)

class Training(Dataset):
    def __init__(self,rows):
        self.values=[];owners=[]
        for r in rows:
            for f in r['features']:self.values.append((f,float(r['video']['label'])));owners.append(r['video'])
        self.mass=weights(owners)
    def __len__(self):return len(self.values)
    def __getitem__(self,i):return *self.values[i],float(self.mass[i])

def scores(model,rows,device,mode='normal'):
    owners=[];values=[];model.eval()
    with torch.inference_mode():
        for r in rows:
            x=r['features'].copy()
            if not len(x):continue
            if mode=='shuffled':x=x[:,np.random.default_rng(103).permutation(29)]
            elif mode=='repeat_first':x[:]=x[:,:1]
            values.extend(model(torch.from_numpy(x).to(device)).sigmoid().cpu().tolist());owners.extend([r['video']]*len(x))
    return pool(owners,values)

def train(rows,kind):
    out=RUN/'mouth'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    cfg={'source_sha256':digest(__file__),'features_sha256':digest(RUN/'mouth/features/config.json'),'kind':kind,'epochs':16,'patience':3,'fresh_optimizer':True};lock_config(out/'config.json',cfg)
    torch.manual_seed(SEED);device=torch.device('mps');model=MouthHead(kind).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.03)
    training=[r for r in rows if r['video']['partition']=='train'];held=[r for r in rows if r['video']['partition']=='branch_selection'];data=Training(training);best=float('inf');bad=0;history=[];start=1
    if (out/'last.pt').exists():
        p=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert p['config']==cfg;model.load_state_dict(p['state']);opt.load_state_dict(p['optimizer']);best=p['best'];bad=p['bad'];history=p['history'];start=p['epoch']+1;torch.set_rng_state(p['rng']);torch.mps.set_rng_state(p['mps_rng'])
    for epoch in range(start,17):
        if bad>=3:break
        model.train();total=0.;n=0;status('mouth_'+kind,epoch=epoch,clips=len(data))
        for x,y,w in DataLoader(data,batch_size=128,shuffle=True):
            opt.zero_grad(set_to_none=True);target=y.to(device,dtype=torch.float32)*.98+.01;loss=(nn.functional.binary_cross_entropy_with_logits(model(x.to(device)),target,reduction='none')*w.to(device,dtype=torch.float32)).mean();assert torch.isfinite(loss)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);n+=len(x)
        value=objective(scores(model,held,device),[r['video'] for r in held]);history.append({'epoch':epoch,'train_loss':total/n,'selection_loss':value});packet={'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'config':cfg}
        if value<best:best=value;bad=0;torch.save(packet,out/'best.pt')
        else:bad+=1
        temporary=out/'last.tmp';torch.save({**packet,'optimizer':opt.state_dict(),'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temporary);temporary.replace(out/'last.pt');write_json(out/'history.json',history)
    p=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(p['state']);write_json(out/'development_scores.json',scores(model,[r for r in rows if r['video']['partition']!='train'],device))
    write_json(out/'controls.json',{mode:scores(model,held,device,mode) for mode in ('shuffled','repeat_first')});write_json(out/'selection_lock.json',{'loss':best,'selected_epoch':p['epoch'],'checkpoint_sha256':digest(out/'best.pt')})

def main():
    torch.set_num_threads(2)
    if not (RUN/'mouth/features/complete.json').exists():prepare()
    rows=records()
    for kind in ('pooled','tcn'):train(rows,kind)
    losses={k:read(RUN/'mouth'/k/'selection_lock.json')['loss'] for k in ('pooled','tcn')};write_json(RUN/'mouth/selection.json',{'kind':min(losses,key=losses.get),'losses':losses})
    coverage={role:sum(bool(r['features'].shape[0]) for r in rows if r['video']['partition']==role) for role in ('train','branch_selection','fusion_fit','calibration','identity_audit')};write_json(RUN/'mouth/coverage.json',coverage);status('mouth_training_complete',coverage=coverage)

if __name__=='__main__':main()
