"""Fresh ImageNet control versus landmark-derived self-blending supervision."""
from collections import defaultdict
import io,random
import cv2
import numpy as np
from PIL import Image,ImageFilter,ImageEnhance
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
from .campaign6_common import ROOT,RUN,SEED,manifest,read,status,limited
from .full_ffpp import digest,write_json
from .robust_common import objective,lock_config
from .robust_pairs import shared_processing
from .spatial import SpatialModel,load_checkpoint
from .spatial_data import image_transform
from .transfer_common import weights,pool

def self_blend(image,rng):
    """Landmark-derived soft face mask and elastic source warp; SBI-inspired."""
    cv2.setNumThreads(1);pixels=np.asarray(image.resize((224,224)),dtype='float32')
    detector=cv2.FaceDetectorYN.create(str(ROOT/'models/face_detection_yunet_2026may.onnx'),'',(224,224),.8,.3,5000)
    _,faces=detector.detect(pixels.astype('uint8')[:,:,::-1].copy())
    if faces is None:return None
    face=max(faces,key=lambda f:float(f[2]*f[3]));points=face[4:14].reshape(5,2)
    eyes=points[:2];mouth=points[3:];mid=eyes.mean(0);width=max(float(np.linalg.norm(eyes[0]-eyes[1])),10.)
    # Forehead/cheek extensions derive from detected landmarks, not a fixed ellipse.
    extra=np.array([mid+[-.8*width,-.5*width],mid+[.8*width,-.5*width],
        mouth[0]+[-.45*width,.35*width],mouth[1]+[.45*width,.35*width]],dtype='float32')
    hull=cv2.convexHull(np.r_[points,extra].astype('float32')).astype('int32')
    mask=np.zeros((224,224),dtype='float32');cv2.fillConvexPoly(mask,hull,1.)
    if rng.random()<.5:mask=cv2.erode(mask,np.ones((rng.choice([3,5,9]),)*2,dtype='uint8'))
    matrix=cv2.getRotationMatrix2D((112,112),rng.uniform(-7,7),rng.uniform(.92,1.08));matrix[:,2]+=[rng.uniform(-5,5),rng.uniform(-5,5)]
    source=cv2.warpAffine(pixels,matrix,(224,224),borderMode=cv2.BORDER_REFLECT_101)
    random_field=np.array([rng.uniform(-1,1) for _ in range(2*5*5)],dtype='float32').reshape(5,5,2)
    displacement=cv2.resize(random_field,(224,224))*rng.uniform(1,4)
    yy,xx=np.mgrid[:224,:224].astype('float32')
    source=cv2.remap(source,xx+displacement[:,:,0],yy+displacement[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    source=np.clip(source*np.array([rng.uniform(.8,1.2) for _ in range(3)])+rng.uniform(-12,12),0,255).astype('float32')
    if rng.random()<.5:source=cv2.GaussianBlur(source,(0,0),rng.uniform(.3,1.2))
    else:source=np.clip(1.3*source-.3*cv2.GaussianBlur(source,(0,0),1.),0,255)
    mask=cv2.GaussianBlur(mask,(0,0),rng.uniform(1,8))[...,None]*rng.choice([.5,.75,1.])
    return Image.fromarray(np.clip(pixels*(1-mask)+source*mask,0,255).astype('uint8'))

class Inputs(Dataset):
    def __init__(self,samples,videos,kind,epoch):
        self.samples=samples;self.videos=videos;self.kind=kind;self.epoch=epoch;self.transform=image_transform()
        self.mass=weights([videos[s['video_id']] for s in samples])
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        s=self.samples[i];assert digest(s['crop_path'])==s['crop_sha256']
        with Image.open(s['crop_path']) as im:image=im.convert('RGB')
        rng=random.Random(SEED+self.epoch*1000003+i);y=float(s['label']);synthetic=False
        if self.kind=='self_blend' and not y and rng.random()<.5:
            changed=self_blend(image,rng)
            if changed is not None:image=changed;y=1.;synthetic=True
        if self.epoch:image=shared_processing([image],rng)[0]
        return self.transform(image),y,float(self.mass[i]),i

def score(model,samples,videos,device):
    values=[];owners=[];model.eval()
    with torch.inference_mode():
        for x,y,w,ids in DataLoader(Inputs(samples,videos,'natural',0),batch_size=48,num_workers=2):
            values.extend(model(x.to(device)).sigmoid().cpu().tolist());owners.extend(videos[samples[i]['video_id']] for i in ids.tolist())
    return pool(owners,values)

def train(kind,m):
    out=RUN/'spatial'/kind;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    cfg={'kind':kind,'source_sha256':digest(__file__),'manifest_sha256':digest(RUN/'manifest.json'),
        'imagenet_sha256':digest(RUN/'assets/imagenet_resnet18.pth'),'maximum_epochs':10,'patience':3,
        'fresh_optimizer':True,'imported_fakeout_weights':False,'synthetic':'SBI-inspired landmark hull with elastic/source appearance changes, not exact paper reproduction'}
    lock_config(out/'config.json',cfg);torch.manual_seed(SEED);torch.set_num_threads(2);device=torch.device('mps')
    model=SpatialModel(pretrained=False,fine_tune_last_block=True)
    state=torch.load(RUN/'assets/imagenet_resnet18.pth',map_location='cpu',weights_only=True)
    state={k:v for k,v in state.items() if not k.startswith('fc.')};model.encoder.load_state_dict(state,strict=True);model.to(device)
    opt=torch.optim.AdamW([{'params':model.encoder.layer4.parameters(),'lr':1e-5},{'params':model.classifier.parameters(),'lr':3e-4}],weight_decay=.01)
    videos={v['video_id']:v for v in m['videos']};train_samples=[s for s in m['samples'] if s['partition']=='train']
    held=[v for v in m['videos'] if v['partition']=='branch_selection'];held_samples=limited([s for s in m['samples'] if s['partition']=='branch_selection'],4)
    best=float('inf');bad=0;history=[];start=1
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert last['config']==cfg
        model.load_state_dict(last['model_state_dict']);opt.load_state_dict(last['optimizer']);best=last['best'];bad=last['bad'];history=last['history'];start=last['epoch']+1
        torch.set_rng_state(last['rng']);torch.mps.set_rng_state(last['mps_rng'])
    def packet(epoch):return {'schema_version':1,'architecture':'resnet18_layer4_imagenet_linear','epoch':epoch,'config':cfg,
        'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}}
    for epoch in range(start,11):
        if bad>=3:break
        data=Inputs(limited(train_samples,2,epoch-1),videos,kind,epoch);model.train();total=0.;count=0
        status('spatial_'+kind,epoch=epoch,observations=len(data))
        for x,y,w,ids in DataLoader(data,batch_size=24,shuffle=True,num_workers=2):
            opt.zero_grad(set_to_none=True);z=model(x.to(device));target=y.to(device,dtype=torch.float32)*.98+.01
            mass=w.to(device,dtype=torch.float32)
            # Synthetic labels can change class counts; preserve a balanced loss.
            for label in (0,1):
                group=y.to(device,dtype=torch.float32)==label
                if group.any():mass[group]*=.5*len(mass)/mass[group].sum().clamp_min(1e-8)
            loss=(nn.functional.binary_cross_entropy_with_logits(z,target,reduction='none')*mass).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();total+=float(loss.detach().cpu())*len(x);count+=len(x)
            if count%2400==0:print(kind,epoch,count,'/',len(data),flush=True)
        rows=score(model,held_samples,videos,device);value=objective(rows,held);history.append({'epoch':epoch,'train_loss':total/count,'selection_loss':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),out/'best.pt')
        else:bad+=1
        temporary=out/'last.tmp';torch.save({**packet(epoch),'optimizer':opt.state_dict(),'best':best,'bad':bad,'history':history,'rng':torch.get_rng_state(),'mps_rng':torch.mps.get_rng_state()},temporary);temporary.replace(out/'last.pt');write_json(out/'history.json',history)
        print('spatial validation',kind,history[-1],flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['model_state_dict'])
    rows=score(model,limited([s for s in m['samples'] if s['partition'] not in ('train','excluded_identity')],8),videos,device)
    write_json(out/'development_scores.json',rows);write_json(out/'selection_lock.json',{'selected_epoch':selected['epoch'],'loss':best,'checkpoint_sha256':digest(out/'best.pt'),'scores_sha256':digest(out/'development_scores.json')})

def main():
    m=manifest()
    for kind in ('natural','self_blend'):train(kind,m)
    options={k:read(RUN/'spatial'/k/'selection_lock.json')['loss'] for k in ('natural','self_blend')};chosen=min(options,key=options.get)
    write_json(RUN/'spatial/selection.json',{'kind':chosen,'losses':options,'path':str((RUN/'spatial'/chosen/'best.pt').relative_to(ROOT))})
    status('spatial_complete',selected=chosen)

if __name__=='__main__':main()
