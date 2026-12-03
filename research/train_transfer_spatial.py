"""Mixed-domain layer4 adaptation, independent of all examined final tests."""
import io
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image,ImageFilter
import torch
from torch import nn
from torch.utils.data import DataLoader

from .full_ffpp import digest,write_json
from .spatial import load_checkpoint
from .spatial_data import validate_manifest
from .train_full_spatial import Crops,capped_indices
from .transfer_common import weights,pool,bce,cutoff,metrics,selection_loss

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1';OUT=RUN/'spatial'


class AugmentedCrops(Crops):
    def __getitem__(self,index):
        r=self.samples[index];path=Path(r['crop_path'])
        assert path.is_relative_to(ROOT) and digest(path)==r['crop_sha256']
        with Image.open(path) as source:image=source.convert('RGB')
        image=self.jitter(self.flip(image))
        if random.random()<.5:
            size=random.randint(112,224);image=image.resize((size,size),Image.Resampling.BILINEAR).resize((224,224),Image.Resampling.BILINEAR)
        if random.random()<.3:image=image.filter(ImageFilter.GaussianBlur(random.uniform(.1,1.)))
        if random.random()<.7:
            stream=io.BytesIO();image.save(stream,format='JPEG',quality=random.randint(35,100));stream.seek(0);image=Image.open(stream).convert('RGB')
        return self.transform(image),float(r['label']),float(self.weights[index])


def evaluate(model,samples,videos,device):
    owners={r['video_id']:r for r in videos};scores=[];model.eval()
    with torch.inference_mode():
        for images,_,_ in DataLoader(Crops(ROOT,samples),batch_size=32):
            scores.extend(model(images.to(device)).sigmoid().cpu().tolist())
    rows=pool([owners[s['video_id']] for s in samples],scores)
    return rows


def main():
    torch.set_num_threads(2);random.seed(20261126);torch.manual_seed(20261126)
    while not (RUN/'manifest.json').exists():
        if 'Traceback' in (RUN/'warnings.log').read_text():raise RuntimeError('Data preparation failed; inspect transfer warnings')
        time.sleep(15)
    OUT.mkdir(exist_ok=True);manifest=json.loads((RUN/'manifest.json').read_text());validate_manifest(manifest)
    assert all(v['split'] in ('train','val') for v in manifest['videos'])
    if (OUT/'selection_lock.json').exists():print('Spatial adaptation already selected.',flush=True);return
    device=torch.device('mps');assert torch.backends.mps.is_available()
    parent=ROOT/'runs/spatial_full_local_fresh_v1/selected.pt'
    model,packet=load_checkpoint(parent,device)
    config={'parent_weights_sha256':digest(parent),'optimizer_imported':False,'manifest_sha256':digest(RUN/'manifest.json'),
        'protocol_sha256':digest(RUN/'protocol.json'),'epochs':8,'patience':3,'batch_size':16,'seed':20261126,
        'layer4_lr':1e-5,'head_lr':1e-4,'cap_per_video':8,'validation_fpr_budget_per_domain':.1,
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_transfer_spatial.py','transfer_common.py','spatial.py','train_full_spatial.py')}}
    config_path=OUT/'config.json'
    if config_path.exists():assert json.loads(config_path.read_text())==config
    else:write_json(config_path,config)
    optimizer=torch.optim.AdamW([{'params':model.encoder.layer4.parameters(),'lr':1e-5},{'params':model.classifier.parameters(),'lr':1e-4}],weight_decay=1e-4)
    videos={split:[v for v in manifest['videos'] if v['split']==split] for split in ('train','val')}
    samples={split:[s for s in manifest['samples'] if s['split']==split] for split in ('train','val')}
    for split in samples:
        from collections import Counter
        c=Counter(s['video_id'] for s in samples[split]);samples[split]=[s for s in samples[split] if c[s['video_id']]>=3]
    val_samples=[samples['val'][i] for i in capped_indices(samples['val'],8)]
    history=[];best=float('inf');bad=0;start=1
    if (OUT/'last.pt').exists():
        last=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True)
        assert last['config']==config;model.load_state_dict(last['model_state_dict']);optimizer.load_state_dict(last['optimizer_state_dict'])
        history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1
        random.setstate(last['python_rng']);torch.set_rng_state(last['torch_rng'])
    def checkpoint(epoch):
        return {**packet,'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
            'config':config,'epoch':epoch,'pilot_training_only':False,'decision_threshold':.5}
    for epoch in range(start,9):
        if bad>=3:break
        begun=time.monotonic();subset=[samples['train'][i] for i in capped_indices(samples['train'],8,20261126+epoch)]
        lookup={v['video_id']:v for v in videos['train']};mass=weights([lookup[s['video_id']] for s in subset])
        dataset=AugmentedCrops(ROOT,subset,weights=mass);model.train();total=0;count=0
        for step,(images,labels,w) in enumerate(DataLoader(dataset,batch_size=16,shuffle=False)):
            optimizer.zero_grad(set_to_none=True);logits=model(images.to(device))
            loss=(nn.functional.binary_cross_entropy_with_logits(logits,labels.to(device,dtype=torch.float32),reduction='none')*w.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach().cpu())*len(images);count+=len(images)
            if step%200==0:print('Transfer spatial epoch',epoch,'crops',count,'/',len(dataset),'loss',total/count,flush=True)
        rows=evaluate(model,val_samples,videos['val'],device);value=selection_loss(rows)
        history.append({'epoch':epoch,'training_loss':total/count,'validation_loss':value,'seconds':time.monotonic()-begun})
        if value<best:best=value;bad=0;torch.save(checkpoint(epoch),OUT/'best.pt')
        else:bad+=1
        torch.save({**checkpoint(epoch),'optimizer_state_dict':optimizer.state_dict(),'history':history,'best':best,'bad':bad,
            'python_rng':random.getstate(),'torch_rng':torch.get_rng_state()},OUT/'last.pt')
        write_json(OUT/'history.json',history);print('Transfer spatial validation',history[-1],flush=True)
    selected=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['model_state_dict'])
    rows=evaluate(model,samples['val'],videos['val'],device);threshold,domains=cutoff(rows)
    baseline,_=load_checkpoint(parent,device);old_rows=evaluate(baseline,samples['val'],videos['val'],device)
    old_cutoff,_=cutoff(old_rows)
    selected['decision_threshold']=threshold;selected['threshold_selection']={'rule':'Single threshold meets <=10% validation authentic FPR in every represented domain','by_domain_cutoff':domains}
    torch.save(selected,OUT/'selected.pt')
    report={'split':'val','selected_epoch':selected['epoch'],'candidate':metrics(rows,threshold),
        'baseline_original_cutoff':metrics(old_rows,packet['decision_threshold']),
        'baseline_recalibrated':metrics(old_rows,old_cutoff),'validation_scores':rows,'baseline_scores':old_rows,
        'threshold':threshold,'baseline_recalibrated_threshold':old_cutoff,'test_evaluated':False}
    write_json(OUT/'report.json',report)
    write_json(OUT/'selection_lock.json',{'checkpoint_sha256':digest(OUT/'selected.pt'),'validation_report_sha256':digest(OUT/'report.json'),
        'protocol_sha256':digest(RUN/'protocol.json'),'threshold':threshold,'fresh_test_accessed':False})
    print('COMPLETE spatial transfer selection',report['candidate'],flush=True)


if __name__=='__main__':main()
