"""Controlled selective encoder adaptation, with and without realistic corruption."""
from collections import defaultdict
import io,json,random
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from .experiment5_common import ROOT,RUN,ENCODER,SEED,initialize,status
from .full_ffpp import digest,write_json
from .robust_common import objective,lock_config
from .spatial import load_checkpoint
from .spatial_data import image_transform
from .transfer_common import weights,pool


def corrupt(image,rng):
    """Same parameter distribution for both labels; no fabricated manipulation labels."""
    image=image.copy();w,h=image.size
    if rng.random()<.5:
        f=rng.uniform(.65,1.);cw,ch=round(w*f),round(h*f)
        x,y=rng.randrange(w-cw+1),rng.randrange(h-ch+1)
        image=image.crop((x,y,x+cw,y+ch)).resize((w,h),Image.Resampling.BILINEAR)
    if rng.random()<.7:
        side=rng.choice([96,128,160,192]);image=image.resize((side,side),Image.Resampling.BILINEAR).resize((w,h),Image.Resampling.BILINEAR)
    if rng.random()<.35:image=image.filter(ImageFilter.GaussianBlur(rng.uniform(.2,.8)))
    if rng.random()<.35:image=ImageEnhance.Brightness(image).enhance(rng.uniform(.8,1.2))
    if rng.random()<.8:
        b=io.BytesIO();image.save(b,format='JPEG',quality=rng.randint(45,95));b.seek(0)
        with Image.open(b) as restored:image=restored.convert('RGB')
    return image


class Crops(Dataset):
    def __init__(self,items,videos,aug=False,epoch=0):
        self.items=items;self.videos=videos;self.aug=aug;self.epoch=epoch;self.transform=image_transform()
        self.mass=weights([videos[s['video_id']] for s in items])
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        s=self.items[i];p=ROOT/s['crop_path']
        assert digest(p)==s['crop_sha256']
        with Image.open(p) as im:image=im.convert('RGB')
        if self.aug:image=corrupt(image,random.Random(SEED+self.epoch*1000003+i))
        return self.transform(image),float(s['label']),float(self.mass[i]),i


def limited(samples,n,epoch=0):
    grouped=defaultdict(list)
    for s in samples:grouped[s['video_id']].append(s)
    out=[]
    for values in grouped.values():
        values=sorted(values,key=lambda s:s['timestamp_seconds_estimated'])
        ids=np.unique(np.linspace(0,len(values)-1,min(n,len(values))).astype(int))
        out.extend(values[(int(i)+epoch)%len(values)] for i in ids)
    return out


def score(model,samples,videos,device):
    values=[];owners=[]
    with torch.inference_mode():
        for x,y,w,ids in DataLoader(Crops(samples,videos),batch_size=64,num_workers=2):
            values.extend(model(x.to(device)).sigmoid().cpu().tolist())
            owners.extend(videos[samples[i]['video_id']] for i in ids.tolist())
    return pool(owners,values)


def train(name,m,device):
    out=RUN/'encoders'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    videos={v['video_id']:v for v in m['videos']};training=[s for s in m['samples'] if s['split']=='train']
    held=[s for s in m['samples'] if videos[s['video_id']]['partition']=='branch_selection']
    val=limited(held,4);expected=[v for v in m['videos'] if v['partition']=='branch_selection']
    torch.manual_seed(SEED);model,packet=load_checkpoint(ENCODER,device)
    model.fine_tune_last_block=True
    for p in model.encoder.parameters():p.requires_grad_(False)
    for layer in (model.encoder.layer3,model.encoder.layer4):
        for p in layer.parameters():p.requires_grad_(True)
    optimizer=torch.optim.AdamW([{'params':model.encoder.layer3.parameters(),'lr':3e-6},
        {'params':model.encoder.layer4.parameters(),'lr':6e-6},{'params':model.classifier.parameters(),'lr':3e-5}],weight_decay=.001)
    cfg={'name':name,'encoder_sha256':digest(ENCODER),'protocol_sha256':digest(RUN/'protocol.json'),
         'source_sha256':digest(__file__),'epochs':8,'patience':2,'fresh_optimizer':True}
    lock_config(out/'config.json',cfg)
    history=[];best=float('inf');bad=0;start=1
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert last['config']==cfg
        model.load_state_dict(last['model_state_dict']);optimizer.load_state_dict(last['optimizer'])
        history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1;torch.set_rng_state(last['rng']);torch.mps.set_rng_state(last['mps_rng'])
    def save(epoch):return {**packet,'architecture':'resnet18_layer4_imagenet_linear','epoch':epoch,
        'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'experiment5_config':cfg}
    for epoch in range(start,9):
        if bad>=2:break
        selected=limited(training,2,epoch-1);data=Crops(selected,videos,name=='corruption',epoch)
        status('encoder_'+name,epoch=epoch,observations=len(data));model.train()
        # All normalization statistics stay frozen, including the newly unfrozen layer3.
        for layer in model.modules():
            if isinstance(layer,nn.BatchNorm2d):layer.eval()
        total=0.;count=0
        for x,y,w,ids in DataLoader(data,batch_size=24,shuffle=True,num_workers=2):
            optimizer.zero_grad(set_to_none=True);z=model(x.to(device));target=y.to(device,dtype=torch.float32)*.98+.01
            loss=(nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none')*w.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
            total+=float(loss.detach().cpu())*len(x);count+=len(x)
            if count%2400==0:print(name,'epoch',epoch,count,'/',len(data),flush=True)
        model.eval();rows=score(model,val,videos,device);value=objective(rows,expected)
        history.append({'epoch':epoch,'train_loss':total/count,'selection_loss':value})
        if value<best:best=value;bad=0;torch.save(save(epoch),out/'best.pt')
        else:bad+=1
        last={**save(epoch),'config':cfg,'optimizer':optimizer.state_dict(),'history':history,'best':best,'bad':bad,
              'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()}
        temp=out/'last.tmp';torch.save(last,temp);temp.replace(out/'last.pt');write_json(out/'history.json',history)
        print('encoder validation',name,history[-1],flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['model_state_dict']);model.eval()
    validation=[s for s in m['samples'] if s['split']=='val']
    rows=score(model,limited(validation,8),videos,device);write_json(out/'validation_scores.json',rows)
    write_json(out/'selection_lock.json',{'checkpoint_sha256':digest(out/'best.pt'),'selected_epoch':selected['epoch'],'selection_loss':best,
        'source_sha256':digest(__file__),'validation_scores_sha256':digest(out/'validation_scores.json')})
    del model,optimizer;torch.mps.empty_cache()


def main():
    m=initialize();torch.set_num_threads(2);assert torch.backends.mps.is_available();device=torch.device('mps')
    for name in ('adapted','corruption'):train(name,m,device)
    held=[v for v in m['videos'] if v['partition']=='branch_selection'];videos={v['video_id']:v for v in m['videos']}
    samples=limited([s for s in m['samples'] if videos[s['video_id']]['partition']=='branch_selection'],8)
    parent,_=load_checkpoint(ENCODER,device);base=score(parent,samples,videos,device);losses={'parent':objective(base,held)}
    for name in ('adapted','corruption'):
        rows=json.loads((RUN/'encoders'/name/'validation_scores.json').read_text())
        losses[name]=objective([r for r in rows if r['partition']=='branch_selection'],held)
    choice=min(losses,key=losses.get)
    path=ENCODER if choice=='parent' else RUN/'encoders'/choice/'best.pt'
    write_json(RUN/'encoders/selection.json',{'selected':choice,'path':str(path.relative_to(ROOT)),'sha256':digest(path),'selection_losses':losses,
        'rule':'Branch-selection balanced domain BCE, equal eight-frame aggregation.'})
    status('encoders_complete',selected=choice,losses=losses)


if __name__=='__main__':main()
