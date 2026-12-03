"""Matched frozen, end-to-end, alternating, registered and consistency clip learners."""
from collections import OrderedDict
import io,os,shutil,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .campaign7_common import ROOT,RUN,SEED,read,manifest,key,status,describe
from .campaign7_clips import load_meta,unpack
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .transfer_common import weights,pool
from .campaign6_temporal import Temporal

KINDS=('frozen','joint_raw','alternating','joint_aligned','augmented','consistent')

class VideoModel(nn.Module):
    def __init__(self,warmup):
        super().__init__();self.image,_=load_checkpoint(warmup,torch.device('cpu'));self.temporal=Temporal('joint_contrastive')
        for p in self.image.parameters():p.requires_grad_(False)
        for p in self.image.encoder.layer4[1].parameters():p.requires_grad_(True)
    def forward(self,prefix,lengths):
        b,t=prefix.shape[:2];x=self.image.encoder.layer4[1](prefix.flatten(0,1));features=torch.flatten(self.image.encoder.avgpool(x),1).reshape(b,t,512)
        return self.temporal(features,lengths)
    def prefix(self,images):
        # This explicit storage transform is also applied in uncached inference.
        with torch.no_grad():return self.image.encoder.layer4[0](self.image.encode_prefix(images)).half().float()

def prepare_prefix(rows,view):
    out=RUN/'prefix'/view;out.mkdir(parents=True,exist_ok=True)
    cfg={'warmup_sha256':digest(RUN/'warmup/best.pt'),'clips_config_sha256':digest(RUN/'clips/config.json'),
        'source_sha256':digest(__file__),'view':view,'storage':'float16 frozen stem through layer4.0 activations; identical half/float round-trip at runtime'}
    lock_config(out/'config.json',cfg)
    rows=(r for r in rows if view!='degraded' or r['video']['partition']=='train');device=torch.device('mps');image,_=load_checkpoint(RUN/'warmup/best.pt',device);transform=image_transform();expected=sum(v['partition']!='excluded_identity' and (view!='degraded' or v['partition']=='train') for v in manifest()['videos'])
    for number,r in enumerate(rows,1):
        p=out/(key(r['video']['video_id'])+'.npz');meta=p.with_suffix('.json')
        if meta.exists():assert digest(p)==read(meta)['sha256'];continue
        if shutil.disk_usage(RUN).free<8*1024**3:raise RuntimeError('Prefix cache reached the reserved 8-GB free-space margin')
        src=RUN/'clips'/(key(r['video']['video_id'])+'.npz');assert digest(src)==r['arrays_sha256']
        with np.load(src,allow_pickle=False) as arrays:
            offsets=arrays[view+'_offsets'];ids=[i for i in range(len(offsets)-1) if offsets[i+1]>offsets[i]];pixels=unpack(arrays,view,ids)
        features=[]
        with torch.inference_mode():
            for start in range(0,len(pixels),64):
                x=torch.stack([transform(Image.fromarray(p)) for p in pixels[start:start+64]]).to(device);features.extend(image.encoder.layer4[0](image.encode_prefix(x)).half().cpu().numpy())
        a=np.zeros((len(r['frames']),512,7,7),dtype='float16')
        if ids:a[ids]=np.asarray(features,dtype='float16')
        temporary=p.with_suffix('.tmp.npz');np.savez_compressed(temporary,features=a);temporary.replace(p);write_json(meta,{'sha256':digest(p),'crop_arrays_sha256':r['arrays_sha256']})
        if number%50==0:status('prefix_'+view,completed=number,expected=expected)
    write_json(out/'complete.json',{'state':'complete','videos':expected,'config_sha256':digest(out/'config.json')})

class Windows(Dataset):
    def __init__(self,rows,kind):
        self.rows=rows;self.kind=kind;self.cache=OrderedDict();self.mass=weights([r['video'] for r in rows]);self.verified=set()
    def __len__(self):return len(self.rows)
    def array(self,r,view):
        k=(r['video']['video_id'],view)
        if k not in self.cache:
            p=RUN/'prefix'/view/(key(k[0])+'.npz');meta=read(p.with_suffix('.json'))
            if k not in self.verified:assert digest(p)==meta['sha256'];self.verified.add(k)
            with np.load(p,allow_pickle=False) as a:self.cache[k]=a['features']
            while len(self.cache)>12:self.cache.popitem(last=False)
        value=self.cache.pop(k);self.cache[k]=value;return value
    def __getitem__(self,index):
        i,j=index;r=self.rows[i];w=r['windows'][j];n=len(w);ids=w+[w[-1]]*(16-n);view='raw' if self.kind in ('frozen','joint_raw','alternating') else 'aligned'
        x=self.array(r,view)[ids].astype('float32');pair=self.kind in ('augmented','consistent') and r['pair_available'][j]
        other=self.array(r,'degraded')[ids].astype('float32') if pair else x.copy()
        return x,other,n,float(r['video']['label']),float(self.mass[i]),int(pair),i

def indices(rows,epoch=0,all_windows=False):
    result=[]
    for i,r in enumerate(rows):
        if not r['windows']:continue
        choices=range(len(r['windows'])) if all_windows else [(epoch+i)%len(r['windows'])]
        result.extend((i,j) for j in choices)
    return result

def scores(model,rows,kind,device,all_windows=True,mode='normal'):
    model.eval();owners=[];values=[];data=Windows(rows,kind);items=indices(rows,all_windows=all_windows);batch=read(RUN/'video/resource_lock.json')['batch_windows']
    with torch.inference_mode():
        for x,other,n,y,w,pair,ids in DataLoader(data,batch_size=batch,sampler=items,num_workers=2):
            if mode=='shuffled':
                x=x.clone()
                for i,length in enumerate(n.tolist()):x[i,:length]=x[i,torch.randperm(length,generator=torch.Generator().manual_seed(103+i))]
            elif mode=='repeat_first':x=x[:,:1].expand_as(x).clone()
            values.extend(model(x.to(device),n).sigmoid().cpu().tolist());owners.extend(rows[i]['video'] for i in ids.tolist())
    return pool(owners,values)

def symmetric_bernoulli_kl(a,b):return .5*(a.sigmoid()-b.sigmoid())*(a-b)

def train(rows,kind):
    out=RUN/'video'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    device=torch.device('mps');torch.manual_seed(SEED);model=VideoModel(RUN/'warmup/best.pt').to(device);frozen=kind=='frozen'
    for p in model.image.encoder.layer4[1].parameters():p.requires_grad_(not frozen)
    opt=torch.optim.AdamW([{'params':list(model.image.encoder.layer4[1].parameters()),'lr':1e-6},{'params':model.temporal.parameters(),'lr':.0003}],weight_decay=.02)
    cfg={'kind':kind,'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),'warmup_sha256':digest(RUN/'warmup/best.pt'),
        'resource_sha256':digest(RUN/'video/resource_lock.json'),'epochs':8,'patience':3,'consistency_weight':.1 if kind=='consistent' else 0.,'fresh_optimizer':True,'trainable_image_block':'layer4.1'}
    lock_config(out/'config.json',cfg);training=[r for r in rows if r['video']['partition']=='train'];held=[r for r in rows if r['video']['partition']=='branch_selection']
    data=Windows(training,kind);best=float('inf');bad=0;history=[];start=1;batch=read(RUN/'video/resource_lock.json')['batch_windows']
    if (out/'last.pt').exists():
        p=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert p['config']==cfg;model.load_state_dict(p['state']);opt.load_state_dict(p['optimizer']);best=p['best'];bad=p['bad'];history=p['history'];start=p['epoch']+1;torch.set_rng_state(p['rng']);torch.mps.set_rng_state(p['mps_rng'])
    def packet(epoch):return {'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'config':cfg}
    for epoch in range(start,9):
        if bad>=3:break
        items=indices(training,epoch-1);rng=np.random.default_rng(SEED+epoch);rng.shuffle(items);model.train();total=0.;count=0;status('video_'+kind,epoch=epoch,windows=len(items))
        for step,(x,other,n,y,w,pair,ids) in enumerate(DataLoader(data,batch_size=batch,sampler=items,num_workers=2)):
            if kind=='alternating':
                spatial_turn=(epoch+step)%2==0
                for p in model.image.encoder.layer4[1].parameters():p.requires_grad_(spatial_turn)
                for p in model.temporal.parameters():p.requires_grad_(not spatial_turn)
            opt.zero_grad(set_to_none=True);a=model(x.to(device),n);target=y.to(device,dtype=torch.float32)*.98+.01;losses=nn.functional.binary_cross_entropy_with_logits(a,target,reduction='none')
            pair=pair.to(device,dtype=torch.bool)
            if pair.any():
                b=model(other.to(device),n);second=nn.functional.binary_cross_entropy_with_logits(b,target,reduction='none');losses=torch.where(pair,.5*(losses+second),losses)
                if kind=='consistent':losses+=.1*symmetric_bernoulli_kl(a,b)*pair
            loss=(losses*w.to(device,dtype=torch.float32)).mean();assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);count+=len(x)
            if count%800==0:print(kind,epoch,count,'/',len(items),flush=True)
        value=objective(scores(model,held,kind,device,all_windows=False),[r['video'] for r in held]);history.append({'epoch':epoch,'train_loss':total/count,'selection_loss':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),out/'best.pt')
        else:bad+=1
        temporary=out/'last.tmp';torch.save({**packet(epoch),'optimizer':opt.state_dict(),'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temporary);temporary.replace(out/'last.pt');write_json(out/'history.json',history);print('Video selection',kind,history[-1],flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['state']);dev=[r for r in rows if r['video']['partition']!='train']
    values=scores(model,dev,kind,device);write_json(out/'development_scores.json',values)
    if kind=='frozen':
        unrestricted=[{**r,'windows':r['raw_windows'],'pair_available':[False]*len(r['raw_windows'])} for r in dev]
        write_json(out/'unrestricted_coverage_scores.json',scores(model,unrestricted,kind,device))
    controls={m:scores(model,held,kind,device,mode=m) for m in ('shuffled','repeat_first')};write_json(out/'controls.json',controls)
    write_json(out/'selection_lock.json',{'checkpoint_sha256':digest(out/'best.pt'),'loss':best,'selected_epoch':selected['epoch'],'test_used':False})

def main():
    torch.set_num_threads(2);rows=None
    def ready_rows():
        for v in manifest()['videos']:
            if v['partition']=='excluded_identity':continue
            p=RUN/'clips'/(key(v['video_id'])+'.json')
            while not p.exists():
                if (RUN/'clips/complete.json').exists():raise RuntimeError('Clip completion seal exists with a missing record')
                pid=read(RUN/'jobs.json')['clips_pid']
                try:os.kill(pid,0)
                except ProcessLookupError:raise RuntimeError('Clip preparation stopped before producing '+v['video_id'])
                time.sleep(5)
            yield read(p)
    for view,kinds in [('raw',('frozen','joint_raw','alternating')),('aligned',('joint_aligned','augmented','consistent'))]:
        if all((RUN/'video'/k/'selection_lock.json').exists() for k in kinds):continue
        if rows is None:
            prepare_prefix(ready_rows(),view);rows=load_meta()
        else:prepare_prefix(rows,view)
        if view=='aligned':prepare_prefix(rows,'degraded')
        for kind in kinds:train(rows,kind)
        # Derived activations are regenerable; preserve the pixels, weights and all seals.
        shutil.rmtree(RUN/'prefix'/view)
        if view=='aligned':shutil.rmtree(RUN/'prefix/degraded')
    losses={k:read(RUN/'video'/k/'selection_lock.json')['loss'] for k in KINDS};write_json(RUN/'video/selection.json',{'kind':min(losses,key=losses.get),'losses':losses});status('video_training_complete',losses=losses)

if __name__=='__main__':main()
