"""Train-only ImageNet warmup, with repaired calibration excluded from gradients."""
import random
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .campaign7_common import ROOT,RUN,SEED,IMAGENET,manifest,limited,status
from .full_ffpp import digest,write_json
from .robust_common import lock_config,objective
from .robust_pairs import shared_processing
from .spatial import SpatialModel
from .spatial_data import image_transform
from .transfer_common import weights,pool

class Crops(Dataset):
    def __init__(self,samples,videos,epoch=0):
        self.samples=samples;self.videos=videos;self.epoch=epoch;self.transform=image_transform();self.mass=weights([videos[s['video_id']] for s in samples])
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i];assert digest(s['crop_path'])==s['crop_sha256']
        with Image.open(s['crop_path']) as im:image=im.convert('RGB')
        if self.epoch:image=shared_processing([image],random.Random(SEED+self.epoch*1000003+i))[0]
        return self.transform(image),float(s['label']),float(self.mass[i]),i

def score(model,samples,videos,device):
    model.eval();values=[];owners=[]
    with torch.inference_mode():
        for x,y,w,ids in DataLoader(Crops(samples,videos),batch_size=48,num_workers=2):
            values.extend(model(x.to(device)).sigmoid().cpu().tolist());owners.extend(videos[samples[i]['video_id']] for i in ids.tolist())
    return pool(owners,values)

def main():
    out=RUN/'warmup';out.mkdir(exist_ok=True)
    if (out/'selection_lock.json').exists():return
    cfg={'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),'imagenet_sha256':digest(IMAGENET),'epochs':8,'patience':2,'fresh_optimizer':True,'fakeout_checkpoint_imported':False}
    lock_config(out/'config.json',cfg);torch.manual_seed(SEED);torch.set_num_threads(2);device=torch.device('mps');assert torch.backends.mps.is_available()
    model=SpatialModel(False,True);state=torch.load(IMAGENET,map_location='cpu',weights_only=True);model.encoder.load_state_dict({k:v for k,v in state.items() if not k.startswith('fc.')});model.to(device)
    opt=torch.optim.AdamW([{'params':model.encoder.layer4.parameters(),'lr':1e-5},{'params':model.classifier.parameters(),'lr':.0003}],weight_decay=.01)
    m=manifest();videos={v['video_id']:v for v in m['videos']};training=[s for s in m['samples'] if s['partition']=='train'];held=limited([s for s in m['samples'] if s['partition']=='branch_selection'],4);expected=[v for v in m['videos'] if v['partition']=='branch_selection']
    start=1;best=float('inf');bad=0;history=[]
    if (out/'last.pt').exists():
        p=torch.load(out/'last.pt',weights_only=True,map_location='cpu');assert p['config']==cfg;model.load_state_dict(p['model_state_dict']);opt.load_state_dict(p['optimizer']);start=p['epoch']+1;best=p['best'];bad=p['bad'];history=p['history'];torch.set_rng_state(p['rng']);torch.mps.set_rng_state(p['mps_rng'])
    def packet(epoch):return {'schema_version':1,'architecture':'resnet18_layer4_imagenet_linear','model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'config':cfg}
    for epoch in range(start,9):
        if bad>=2:break
        data=Crops(limited(training,2,epoch-1),videos,epoch);model.train();total=0.;count=0;status('fresh_image_warmup',epoch=epoch,observations=len(data))
        for x,y,w,ids in DataLoader(data,batch_size=24,shuffle=True,num_workers=2):
            opt.zero_grad(set_to_none=True);target=y.to(device,dtype=torch.float32)*.98+.01;loss=(nn.functional.binary_cross_entropy_with_logits(model(x.to(device)),target,reduction='none')*w.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);count+=len(x)
            if count%2400==0:print('warmup',epoch,count,'/',len(data),flush=True)
        value=objective(score(model,held,videos,device),expected);history.append({'epoch':epoch,'train_loss':total/count,'selection_loss':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),out/'best.pt')
        else:bad+=1
        temporary=out/'last.tmp';torch.save({**packet(epoch),'optimizer':opt.state_dict(),'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temporary);temporary.replace(out/'last.pt');write_json(out/'history.json',history);print(history[-1],flush=True)
    p=torch.load(out/'best.pt',weights_only=True,map_location='cpu');write_json(out/'selection_lock.json',{'selected_epoch':p['epoch'],'loss':best,'checkpoint_sha256':digest(out/'best.pt'),'calibration_used_for_training':False})

if __name__=='__main__':main()
