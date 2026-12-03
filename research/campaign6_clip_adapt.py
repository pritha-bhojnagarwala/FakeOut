"""Actual CLIP image projection/normalization adaptation on cached frozen tokens."""
from collections import defaultdict
import numpy as np
from PIL import Image
import torch
from torch import nn
from .campaign6_common import ROOT,RUN,SEED,manifest,read,key,status,limited
from .campaign6_features import clip_model
from .experiment5_features import storage_pixels
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .transfer_common import weights,pool

class Projection(nn.Module):
    def __init__(self):
        super().__init__();self.norm=nn.LayerNorm(768);self.projection=nn.Parameter(torch.empty(768,512));self.head=nn.Linear(512,1)
    def forward(self,x):
        x=nn.functional.normalize(self.norm(x)@self.projection,dim=-1)
        return self.head(x).squeeze(-1)

def make_raw(visual):
    assert visual.pool_type=='tok' and visual.attn_pool is None
    assert visual.ln_post.eps==1e-5
    initial={'norm':{k:v.detach().cpu().clone() for k,v in visual.ln_post.state_dict().items()},'projection':visual.proj.detach().cpu().clone()}
    visual.ln_post=nn.Identity();visual.proj=None
    return initial

def encode_raw(model,transform,images,device):
    outputs=[]
    with torch.inference_mode():
        for start in range(0,len(images),24):
            x=torch.stack([transform(Image.fromarray(p)) for p in images[start:start+24]]).to(device)
            outputs.extend(model(x).cpu().numpy())
    return np.asarray(outputs,dtype='float32').reshape(-1,768)

def prepare():
    out=RUN/'heads/projection';out.mkdir(parents=True,exist_ok=True);cache=out/'raw';cache.mkdir(exist_ok=True)
    lock_config(out/'protocol.json',{'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),'clip_sha256':digest(RUN/'assets/open_clip_model.safetensors'),
        'adaptation':'Only pretrained final LayerNorm and image projection plus new binary head; transformer frozen. Cached pre-normalization tokens exactly reconstruct the frozen encoder.',
        'selection':'Branch-selection loss only, before any audit or test use. Twenty epochs maximum, patience four.'})
    m=manifest();videos=[v for v in m['videos'] if v['partition']!='excluded_identity'];samples=defaultdict(list)
    for s in m['samples']:samples[s['video_id']].append(s)
    torch.set_num_threads(2);device=torch.device('mps');model,transform=clip_model(device);initial=make_raw(model)
    norm=nn.LayerNorm(768).to(device);norm.load_state_dict(initial['norm']);proj=initial['projection'].to(device)
    for start in range(0,len(videos),64):
        p=cache/f'{start:05d}.npz';block=videos[start:start+64];meta=p.with_suffix('.json')
        if meta.exists():
            r=read(meta);assert r['ids']==[v['video_id'] for v in block] and digest(p)==r['sha256'];continue
        images=[];counts=[]
        for v in block:
            own=[]
            for s in limited(samples[v['video_id']],2 if v['partition']=='train' else 4):
                assert digest(s['crop_path'])==s['crop_sha256']
                with Image.open(s['crop_path']) as image:own.append(storage_pixels(np.asarray(image.convert('RGB'))))
            counts.append(len(own));images.extend(own)
        x=encode_raw(model,transform,images,device);offset=0
        # This checks the cached-prefix boundary rather than assuming its location.
        with torch.inference_mode():reconstructed=nn.functional.normalize(norm(torch.from_numpy(x).to(device))@proj,dim=-1).cpu().numpy()
        for v,n in zip(block,counts,strict=True):
            with np.load(RUN/'features'/(key(v['video_id'])+'.npz'),allow_pickle=False) as a:expected=a['clip']
            np.testing.assert_allclose(reconstructed[offset:offset+n],expected,atol=.0002,rtol=.0002);offset+=n
        temporary=p.with_suffix('.tmp.npz');np.savez_compressed(temporary,features=x,counts=np.asarray(counts,dtype='int32'));temporary.replace(p)
        write_json(meta,{'ids':[v['video_id'] for v in block],'sha256':digest(p)})
        status('clip_projection_tokens',completed=min(start+64,len(videos)),expected=len(videos))
    arrays=[];owners=[]
    for start in range(0,len(videos),64):
        block=videos[start:start+64]
        with np.load(cache/f'{start:05d}.npz',allow_pickle=False) as a:
            arrays.append(a['features']);owners.extend(v for v,n in zip(block,a['counts'],strict=True) for _ in range(int(n)))
    return np.concatenate(arrays),owners,initial

def score(model,x,owners,device,partition=None):
    ids=[i for i,v in enumerate(owners) if partition is None or v['partition']==partition];values=[];model.eval()
    with torch.inference_mode():
        for start in range(0,len(ids),512):values.extend(model(torch.from_numpy(x[ids[start:start+512]]).to(device)).sigmoid().cpu().tolist())
    return pool([owners[i] for i in ids],values)

def main():
    out=RUN/'heads/projection'
    if (out/'selection_lock.json').exists():return
    x,owners,initial=prepare();torch.manual_seed(SEED);device=torch.device('mps');model=Projection().to(device);model.norm.load_state_dict(initial['norm'])
    with torch.no_grad():model.projection.copy_(initial['projection'].to(device))
    opt=torch.optim.AdamW([{'params':[model.projection,*model.norm.parameters()],'lr':1e-5},{'params':model.head.parameters(),'lr':.001}],weight_decay=.01)
    training=np.asarray([i for i,v in enumerate(owners) if v['partition']=='train']);mass=weights([owners[i] for i in training]);videos=[v for v in manifest()['videos'] if v['partition']=='branch_selection']
    cfg={'source_sha256':digest(__file__),'protocol_sha256':digest(out/'protocol.json'),'fresh_optimizer':True};lock_config(out/'config.json',cfg)
    best=float('inf');bad=0;history=[];start=1
    if (out/'last.pt').exists():
        p=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert p['config']==cfg
        model.load_state_dict(p['state']);opt.load_state_dict(p['optimizer']);best=p['best'];bad=p['bad'];history=p['history'];start=p['epoch']+1;torch.set_rng_state(p['rng']);torch.mps.set_rng_state(p['mps_rng'])
    for epoch in range(start,21):
        if bad>=4:break
        model.train();total=0.;n=0;permutation=torch.randperm(len(training)).numpy();status('clip_projection_training',epoch=epoch)
        for begin in range(0,len(training),128):
            selected=permutation[begin:begin+128];ids=training[selected];batch=torch.from_numpy(x[ids]).to(device);y=torch.tensor([owners[i]['label']*.98+.01 for i in ids],device=device,dtype=torch.float32)
            opt.zero_grad(set_to_none=True);loss=(nn.functional.binary_cross_entropy_with_logits(model(batch),y,reduction='none')*torch.from_numpy(mass[selected]).to(device)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(ids);n+=len(ids)
        rows=score(model,x,owners,device,'branch_selection');value=objective(rows,videos);history.append({'epoch':epoch,'train_loss':total/n,'selection_loss':value});packet={'state':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'config':cfg}
        if value<best:best=value;bad=0;torch.save(packet,out/'best.pt')
        else:bad+=1
        temporary=out/'last.tmp';torch.save({**packet,'optimizer':opt.state_dict(),'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temporary);temporary.replace(out/'last.pt');write_json(out/'history.json',history)
    p=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(p['state']);rows=score(model,x,owners,device)
    rows=[r for r in rows if r['partition']!='train'];write_json(out/'development_scores.json',rows)
    changed=not torch.equal(p['state']['projection'],initial['projection']);assert changed
    write_json(out/'selection_lock.json',{'loss':best,'selected_epoch':p['epoch'],'checkpoint_sha256':digest(out/'best.pt'),'pretrained_image_projection_changed':changed,'transformer_updated':False,'cached_frozen_embedding_parity_passed':True})

if __name__=='__main__':main()
