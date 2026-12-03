"""Controlled matched-pair and matched-pair-plus-blend spatial experiments."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from .full_ffpp import digest,write_json
from .robust_common import ROOT,RUN,PARENT,SEED,initialize,lock_config,describe,objective
from .robust_pairs import make_pairs,PairedCrops
from .spatial import load_checkpoint
from .train_full_spatial import capped_indices
from .train_transfer_spatial import evaluate


def train(name,manifest,natural,genuine,videos):
    out=RUN/'spatial'/name;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    config={'parent_sha256':digest(PARENT/'spatial/selected.pt'),'protocol_sha256':digest(RUN/'protocol.json'),
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_robust_spatial.py','robust_pairs.py','robust_common.py')},
        'candidate':name,'epochs':6,'patience':2,'layer4_lr':2e-6,'head_lr':2e-5,
        'optimizer_imported':False,'pairs_per_batch':8,'pair_ranking_weight':.1,'pair_margin':.5}
    lock_config(out/'config.json',config)
    torch.manual_seed(SEED);torch.set_num_threads(2);device=torch.device('mps');assert torch.backends.mps.is_available()
    model,packet=load_checkpoint(PARENT/'spatial/selected.pt',device)
    optimizer=torch.optim.AdamW([{'params':model.encoder.layer4.parameters(),'lr':2e-6},{'params':model.classifier.parameters(),'lr':2e-5}],weight_decay=1e-4)
    val_videos=[v for v in manifest['videos'] if v['split']=='val']
    samples=[s for s in manifest['samples'] if s['split']=='val']
    from collections import Counter
    counts=Counter(s['video_id'] for s in samples);samples=[s for s in samples if counts[s['video_id']]>=3]
    capped=[samples[i] for i in capped_indices(samples,8)]
    history=[];best=float('inf');bad=0;start=1
    def save(epoch):return {**packet,'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'epoch':epoch,'robust_config':config}
    if (out/'last.pt').exists():
        last=torch.load(out/'last.pt',weights_only=True,map_location='cpu');assert last['robust_config']==config
        model.load_state_dict(last['model_state_dict']);optimizer.load_state_dict(last['optimizer_state_dict'])
        history=last['history'];best=last['best'];bad=last['bad'];start=last['epoch']+1
    for epoch in range(start,7):
        if bad>=2:break
        dataset=PairedCrops(natural,genuine,videos,name=='matched_pairs_blends',epoch)
        print('Robust spatial',name,'epoch',epoch,'pairs',len(dataset),flush=True)
        model.train();total=0;number=0
        for step,(images,w) in enumerate(DataLoader(dataset,batch_size=8,shuffle=False)):
            optimizer.zero_grad(set_to_none=True)
            logits=model(images.flatten(0,1).to(device)).reshape(-1,2)
            target=torch.tensor([0.,1.],device=device).expand_as(logits)
            classification=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(1)
            ranking=nn.functional.softplus(.5-(logits[:,1]-logits[:,0]))
            loss=((classification+.1*ranking)*w.to(device,dtype=torch.float32)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach().cpu())*len(images);number+=len(images)
            if step%300==0:print('Robust spatial pairs',name,epoch,number,'/',len(dataset),flush=True)
        rows=evaluate(model,capped,val_videos,device);value=objective(rows,val_videos)
        history.append({'epoch':epoch,'training_loss':total/number,'validation_loss':value})
        if value<best:best=value;bad=0;torch.save(save(epoch),out/'best.pt')
        else:bad+=1
        torch.save({**save(epoch),'optimizer_state_dict':optimizer.state_dict(),'history':history,'best':best,'bad':bad},out/'last.pt')
        write_json(out/'history.json',history);print('Robust spatial validation',name,history[-1],flush=True)
    selected=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(selected['model_state_dict'])
    rows=evaluate(model,samples,val_videos,device);report=describe(rows,val_videos)
    report.update(validation_scores=rows,selected_epoch=selected['epoch'],test_evaluated=False)
    selected['decision_threshold']=report['threshold'];torch.save(selected,out/'selected.pt')
    write_json(out/'report.json',report);write_json(out/'selection_lock.json',{'checkpoint_sha256':digest(out/'selected.pt'),'report_sha256':digest(out/'report.json')})
    print('COMPLETE robust spatial',name,report['metrics'],flush=True)


def main():
    manifest=initialize();natural,genuine,videos,excluded=make_pairs(manifest)
    write_json(RUN/'pairing_audit.json',{'natural_sample_pairs':len(natural),'genuine_samples_for_blending':len(genuine),'exclusions':excluded,
        'rule':'Same split, source-related originals, same compression, nearest timestamp within 0.55 seconds. No claim of pixel alignment or verified donor/target mapping.'})
    for name in ('matched_pairs','matched_pairs_blends'):train(name,manifest,natural,genuine,videos)
    reports={n:json.loads((RUN/'spatial'/n/'report.json').read_text()) for n in ('matched_pairs','matched_pairs_blends')}
    choice=min(reports,key=lambda n:reports[n]['selection_loss_with_abstentions'])
    write_json(RUN/'spatial/selection_lock.json',{'selected_candidate':choice,'candidates':{n:digest(RUN/'spatial'/n/'selection_lock.json') for n in reports},'selection':'validation only'})


if __name__=='__main__':main()
