"""Retrain the GRU on the adapted encoder, with validation-only selection."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .full_ffpp import digest,write_json
from .spatial import load_checkpoint
from .train_full_spatial import Crops
from .train_temporal import tracked_windows,TemporalModel
from .transfer_common import weights,pool,cutoff,metrics,selection_loss

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1';OUT=RUN/'temporal'


def encode(encoder,samples,device):
    values=[];encoder.eval()
    with torch.inference_mode():
        for step,(images,_,_) in enumerate(DataLoader(Crops(ROOT,samples),batch_size=32)):
            values.append(encoder.encode(images.to(device)).cpu())
            if step%500==0:print('Transfer temporal encoding',step*32,'/',len(samples),flush=True)
    return torch.cat(values)


def tensors(embeddings,windows,owners):
    indices=torch.tensor([w+[w[-1]]*(8-len(w)) for w in windows])
    return TensorDataset(embeddings[indices],torch.tensor([len(w) for w in windows]),
        torch.tensor([v['label'] for v in owners],dtype=torch.float32),torch.from_numpy(weights(owners)))


def evaluate(model,dataset,owners,device):
    model.eval();scores=[]
    with torch.inference_mode():
        for x,lengths,_,_ in DataLoader(dataset,batch_size=128):
            scores.extend(model(x.to(device),lengths.to(device)).sigmoid().cpu().tolist())
    return pool(owners,scores)


def main():
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    if (OUT/'selection_lock.json').exists():print('Temporal adaptation already selected.',flush=True);return
    while not (RUN/'spatial/selection_lock.json').exists():time.sleep(15)
    device=torch.device('mps');assert torch.backends.mps.is_available()
    checkpoint=RUN/'spatial/selected.pt';encoder,_=load_checkpoint(checkpoint,device)
    manifest=json.loads((RUN/'manifest.json').read_text());assert all(v['split'] in ('train','val') for v in manifest['videos'])
    config={'encoder_sha256':digest(checkpoint),'manifest_sha256':digest(RUN/'manifest.json'),
        'source_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_transfer_temporal.py','transfer_common.py','train_temporal.py')},
        'epochs':12,'patience':3,'seed':20261126,'window':8,'minimum':3,'learning_rate':.001}
    cp=OUT/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config
    else:write_json(cp,config)
    datasets={};owners={};old_dataset=None
    for split in ('train','val'):
        videos=[v for v in manifest['videos'] if v['split']==split];samples=[s for s in manifest['samples'] if s['split']==split]
        windows,owners[split]=tracked_windows(ROOT,videos,samples)
        path=OUT/f'{split}_embeddings.pt'
        if path.exists():
            cache=torch.load(path,map_location='cpu',weights_only=True);assert cache['config']==config
            embeddings=cache['embeddings']
        else:
            embeddings=encode(encoder,samples,device);torch.save({'config':config,'embeddings':embeddings},path)
        datasets[split]=tensors(embeddings,windows,owners[split])
        if split=='val':
            old_encoder,_=load_checkpoint(ROOT/'runs/spatial_full_local_fresh_v1/selected.pt',device)
            old_embeddings=encode(old_encoder,samples,device);old_dataset=tensors(old_embeddings,windows,owners[split])
            del old_encoder,old_embeddings
    del encoder
    torch.manual_seed(20261126);model=TemporalModel().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    history=[];best=float('inf');bad=0;start=1
    if (OUT/'last.pt').exists():
        last=torch.load(OUT/'last.pt',map_location='cpu',weights_only=True);assert last['config']==config
        model.load_state_dict(last['model_state_dict']);optimizer.load_state_dict(last['optimizer_state_dict'])
        history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1;torch.set_rng_state(last['torch_rng'])
    def packet(epoch):return {'epoch':epoch,'window':8,'architecture':'gru','model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':config}
    for epoch in range(start,13):
        if bad>=3:break
        model.train();total=0;count=0
        for x,lengths,y,w in DataLoader(datasets['train'],batch_size=128,shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss=(nn.functional.binary_cross_entropy_with_logits(model(x.to(device),lengths.to(device)),y.to(device),reduction='none')*w.to(device)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach().cpu())*len(x);count+=len(x)
        rows=evaluate(model,datasets['val'],owners['val'],device);value=selection_loss(rows)
        history.append({'epoch':epoch,'training_loss':total/count,'validation_loss':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),OUT/'best.pt')
        else:bad+=1
        torch.save({**packet(epoch),'optimizer_state_dict':optimizer.state_dict(),'history':history,'best':best,'bad':bad,'torch_rng':torch.get_rng_state()},OUT/'last.pt')
        write_json(OUT/'history.json',history);print('Transfer GRU',history[-1],flush=True)
    selected=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['model_state_dict'])
    rows=evaluate(model,datasets['val'],owners['val'],device);threshold,domains=cutoff(rows)
    old_saved=torch.load(ROOT/'runs/temporal_gru_v1/best.pt',map_location='cpu',weights_only=True)
    old=TemporalModel().to(device);old.load_state_dict(old_saved['model_state_dict'])
    old_rows=evaluate(old,old_dataset,owners['val'],device);old_threshold,_=cutoff(old_rows)
    original_threshold=json.loads((ROOT/'runs/temporal_gru_v1/test_selection_lock.json').read_text())['threshold']
    report={'split':'val','candidate':metrics(rows,threshold),'baseline_recalibrated':metrics(old_rows,old_threshold),
        'baseline_original_cutoff':metrics(old_rows,original_threshold),'validation_scores':rows,'baseline_scores':old_rows,
        'threshold':threshold,'baseline_recalibrated_threshold':old_threshold,'selected_epoch':selected['epoch'],'test_evaluated':False}
    write_json(OUT/'report.json',report)
    lock={'epoch':selected['epoch'],'threshold':threshold,'by_domain_cutoff':domains,
        'checkpoint_sha256':digest(OUT/'best.pt'),'spatial_checkpoint_sha256':digest(checkpoint),
        'protocol_sha256':digest(RUN/'protocol.json'),'validation_report_sha256':digest(OUT/'report.json'),'fresh_test_accessed':False}
    write_json(OUT/'test_selection_lock.json',lock);(OUT/'test_selection_lock.sha256').write_text(digest(OUT/'test_selection_lock.json')+'\n')
    write_json(OUT/'selection_lock.json',lock)
    print('COMPLETE temporal transfer selection',report['candidate'],flush=True)


if __name__=='__main__':main()
