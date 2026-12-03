"""Fine-tune only ResNet18 layer4 and its head using train/validation data.

The previously examined test split is intentionally never scored by this command.
Frozen stem/layer1/layer2/layer3 outputs are cached; augmentation remains disabled.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .spatial import choose_device, load_checkpoint, checkpoint_hash
from .spatial_data import FaceCropDataset, validate_manifest
from .train_spatial import metrics_for_split


def cache_prefix(model, dataset, device, batch_size):
    model.eval()
    features, labels = [], []
    for images, targets, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0):
        with torch.no_grad():
            prefix = model.encode_prefix(images.to(device)).cpu()
        if prefix.shape[1:] != (256,14,14) or not torch.isfinite(prefix).all():
            raise RuntimeError('Invalid frozen-prefix features')
        features.append(prefix)
        labels.append(targets.float())
    return torch.cat(features), torch.cat(labels)


def optimizer_for(model, encoder_lr, head_lr):
    return torch.optim.AdamW([
        {'params': model.encoder.layer4.parameters(), 'lr': encoder_lr},
        {'params': model.classifier.parameters(), 'lr': head_lr},
    ], weight_decay=1e-4)


def evaluate_prefix(model, features, labels, device, batch_size, criterion):
    model.eval()
    losses, logits = [], []
    with torch.no_grad():
        for start in range(0,len(labels),batch_size):
            x = features[start:start+batch_size].to(device)
            y = labels[start:start+batch_size].to(device)
            values = model.forward_from_prefix(x)
            if not torch.isfinite(values).all():
                raise RuntimeError('Nonfinite evaluation logits')
            losses.append(float(criterion(values,y))*len(y))
            logits.append(values.cpu())
    return sum(losses)/len(labels), torch.sigmoid(torch.cat(logits)).tolist()


def training_sanity(model, features, labels, device):
    indices = torch.cat([torch.where(labels == label)[0][:2] for label in [0,1]])
    x, y = features[indices].to(device), labels[indices].to(device)
    probe = copy.deepcopy(model).to(device).train()
    initial_block = probe.encoder.layer4[0].conv1.weight.detach().clone()
    initial_prefix = probe.encoder.layer1[0].conv1.weight.detach().clone()
    initial_buffers = {name:value.clone() for name,value in probe.encoder.named_buffers()}
    # A separate four-crop fit at diagnostic learning rates; actual run stays untouched.
    optimizer = optimizer_for(probe,1e-4,1e-3)
    criterion = nn.BCEWithLogitsLoss()
    initial_loss = float(criterion(probe.forward_from_prefix(x),y).detach())
    for step in range(60):
        optimizer.zero_grad()
        loss = criterion(probe.forward_from_prefix(x),y)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite sanity-check loss')
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in probe.parameters() if p.requires_grad):
            raise RuntimeError('Missing/nonfinite trainable gradients')
        if any(p.grad is not None for p in probe.encoder.parameters() if not p.requires_grad):
            raise RuntimeError('Gradients reached the frozen prefix')
        optimizer.step()
        with torch.no_grad():
            logits = probe.forward_from_prefix(x)
            final_loss = float(criterion(logits,y))
            accuracy = float(((logits>=0)==y.bool()).float().mean())
        if final_loss < .05 and accuracy == 1.:
            break
    prefix_unchanged = torch.equal(initial_prefix,probe.encoder.layer1[0].conv1.weight)
    block_changed = not torch.equal(initial_block,probe.encoder.layer4[0].conv1.weight)
    buffers_unchanged = all(torch.equal(initial_buffers[name],value) for name,value in probe.encoder.named_buffers())
    passed = prefix_unchanged and block_changed and buffers_unchanged and final_loss<.05 and accuracy==1.
    result = {'passed':passed,'steps':step+1,'training_crops':len(indices),
              'initial_bce':initial_loss,'final_bce':final_loss,'training_accuracy':accuracy,
              'layer4_weights_changed':block_changed,'frozen_prefix_unchanged':prefix_unchanged,
              'batchnorm_buffers_unchanged':buffers_unchanged,
              'diagnostic_encoder_lr':1e-4,'diagnostic_head_lr':1e-3,
              'note':'Isolated tiny-subset fit; probe model is discarded and does not affect actual training.'}
    if not passed:
        raise RuntimeError('Fine-tuning sanity check failed: '+json.dumps(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--parent-checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--patience',type=int,default=3)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--encoder-lr',type=float,default=1e-5)
    parser.add_argument('--head-lr',type=float,default=1e-4)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    args = parser.parse_args()
    if min(args.epochs,args.patience,args.batch_size,args.threads,args.encoder_lr,args.head_lr)<=0:
        raise ValueError('Training settings must be positive')
    started = time.perf_counter()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest,require_holdout=True)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError('Choose a new run directory; old runs are preserved')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    model,parent = load_checkpoint(args.parent_checkpoint,device)
    if parent['architecture']!='resnet18_frozen_imagenet_linear' or parent['pilot_training_only']:
        raise ValueError('Start from the grouped frozen-encoder baseline, not a pilot or previously fine-tuned model')
    if parent['config']['manifest_sha256']!=digest:
        raise ValueError('Dataset differs from the parent baseline')
    # Validation-only comparison: there is no test Dataset or test image loader.
    datasets = {split:FaceCropDataset(manifest_path,split) for split in ['train','val']}
    model.fine_tune_last_block = True
    for parameter in model.encoder.layer4.parameters():
        parameter.requires_grad_(True)
    output.mkdir(parents=True)
    print('Device:',device,'trainable parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    caches = {}
    for split in ['train','val']:
        caches[split] = cache_prefix(model,datasets[split],device,args.batch_size)
        print('Cached',split,'frozen-prefix tensors:',list(caches[split][0].shape),flush=True)
    x,y = caches['train'];vx,vy = caches['val']
    torch.save({'train_features':x,'train_labels':y,'val_features':vx,'val_labels':vy,
                'manifest_sha256':digest,'parent_checkpoint_sha256':checkpoint_hash(args.parent_checkpoint)}, output/'prefix_cache.pt')
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y==0).sum()/(y==1).sum()),device=device))
    initial_loss,initial_scores = evaluate_prefix(model,vx,vy,device,args.batch_size,criterion)
    baseline = metrics_for_split(datasets['val'],initial_scores)
    baseline['bce'] = initial_loss
    parent_report = args.parent_checkpoint.with_name('report.json')
    if parent_report.is_file():
        original = json.loads(parent_report.read_text())
        expected = next(row['validation_loss'] for row in original['history'] if row['epoch']==parent['epoch'])
        if not np.isclose(initial_loss,expected,rtol=1e-5,atol=1e-6):
            raise RuntimeError('Cached-prefix evaluation differs from the parent validation loss')
    print('Baseline validation BCE:',initial_loss,'video metrics:',baseline['video_level'],flush=True)
    sanity = training_sanity(model,x,y,device)
    (output/'sanity_checks.json').write_text(json.dumps(sanity,indent=2)+'\n')
    print('Sanity:',json.dumps(sanity),flush=True)
    config = {**parent['config'],'frozen_encoder':False,'frozen_prefix':'stem through layer3',
              'trainable_encoder':'layer4 only; all BatchNorm running statistics frozen',
              'epochs':args.epochs,'batch_size':args.batch_size,'encoder_lr':args.encoder_lr,'head_lr':args.head_lr,
              'learning_rate':None,'patience':args.patience,'seed':args.seed,'threads':args.threads,'device':str(device),
              'parent_checkpoint_sha256':checkpoint_hash(args.parent_checkpoint),'parent_epoch':parent['epoch'],
              'manifest_sha256':digest,'augmentation':'none',
              'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
              'test_evaluated':False,
              'source_sha256':{name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                               for name in ['finetune_spatial.py','spatial.py','spatial_data.py','video_utils.py']}}
    optimizer = optimizer_for(model,args.encoder_lr,args.head_lr)
    checkpoint_path = output/'best.pt'
    def save(epoch):
        torch.save({'schema_version':1,'architecture':'resnet18_layer4_imagenet_linear',
                    'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    'optimizer_state_dict':optimizer.state_dict(),'config':config,'epoch':epoch,
                    'pilot_training_only':False,'decision_threshold':parent['decision_threshold'],
                    'detector':parent['detector'],'face_selection':parent['face_selection']},checkpoint_path)
    # Keep the baseline if fine-tuning never improves validation BCE.
    save(0)
    best_loss,selected_epoch,bad_epochs = initial_loss,0,0
    history=[]
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(1,args.epochs+1):
        epoch_started=time.perf_counter()
        model.train()
        order=torch.randperm(len(y),generator=generator)
        total_loss=0.
        for indices in order.split(args.batch_size):
            bx,by=x[indices].to(device),y[indices].to(device)
            optimizer.zero_grad()
            logits=model.forward_from_prefix(bx)
            loss=criterion(logits,by)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if not all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in model.parameters() if p.requires_grad):
                raise RuntimeError('Missing or nonfinite gradients')
            optimizer.step()
            total_loss+=float(loss.detach())*len(by)
        val_loss,scores=evaluate_prefix(model,vx,vy,device,args.batch_size,criterion)
        metrics=metrics_for_split(datasets['val'],scores)
        history.append({'epoch':epoch,'training_batch_mean_bce':total_loss/len(y),
                        'validation_bce':val_loss,'validation_video_metrics':metrics['video_level'],
                        'elapsed_epoch_seconds':time.perf_counter()-epoch_started})
        if val_loss<best_loss-1e-6:
            best_loss,selected_epoch,bad_epochs=val_loss,epoch,0
            save(epoch)
        else:bad_epochs+=1
        (output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print('Epoch',epoch,'train BCE',round(total_loss/len(y),5),'validation BCE',round(val_loss,5),
              'video accuracy',round(metrics['video_level']['accuracy'],4),'seconds',round(history[-1]['elapsed_epoch_seconds'],1),flush=True)
        if bad_epochs>=args.patience:
            print('Early stopping: no validation improvement for',args.patience,'epochs',flush=True)
            break
    loaded,checkpoint=load_checkpoint(checkpoint_path,device)
    evaluation={}
    for split in ['train','val']:
        features,labels=caches[split]
        loss,scores=evaluate_prefix(loaded,features,labels,device,args.batch_size,criterion)
        evaluation[split]=metrics_for_split(datasets[split],scores)
        evaluation[split]['bce']=loss
    evaluation['test']={'status':'not_evaluated','reason':'Previously seen test set excluded from this model-selection experiment; fresh final test pending.'}
    images,_,_=next(iter(DataLoader(datasets['val'],batch_size=args.batch_size,shuffle=False)))
    with torch.no_grad():
        direct=loaded(images.to(device))
        cached=loaded.forward_from_prefix(vx[:len(images)].to(device))
    torch.testing.assert_close(direct,cached,rtol=1e-4,atol=1e-5)
    baseline_model,_=load_checkpoint(args.parent_checkpoint,torch.device('cpu'))
    prefix_unchanged=all(torch.equal(baseline_model.encoder.state_dict()[name],value.cpu())
                         for name,value in loaded.encoder.state_dict().items() if not name.startswith('layer4.'))
    bn_unchanged=all(torch.equal(baseline_model.encoder.state_dict()[name],value.cpu())
                    for name,value in loaded.encoder.state_dict().items() if any(k in name for k in ['running_mean','running_var','num_batches_tracked']))
    assert prefix_unchanged and bn_unchanged
    report={'status':'validation_only_fine_tuning','selected_finetune_epoch':selected_epoch,
            'selection':'lowest validation BCE, including unchanged parent at epoch 0',
            'completed_epochs':len(history),'config':config,'baseline_validation':baseline,
            'evaluation':evaluation,'history':history,'sanity_checks':sanity,
            'verification':{'checkpoint_reload_and_cached_prefix_match':True,'frozen_prefix_unchanged':prefix_unchanged,'batchnorm_buffers_unchanged':bn_unchanged},
            'validation_bce_improved':best_loss<initial_loss-1e-6,
            'elapsed_seconds':time.perf_counter()-started,
            'limitations':['Repeated validation-set selection can overfit validation; a fresh final source-group test is still required.',
                           'Scores remain uncalibrated; only Deepfakes/c23 data were used.',
                           'Only the largest face per sampled frame is classified; there is no tracking.']}
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    ax.plot([0]+[r['epoch'] for r in history],[initial_loss]+[r['validation_bce'] for r in history],'o-',label='Validation BCE')
    ax.axhline(initial_loss,color='gray',linestyle='--',label='Frozen baseline')
    ax.axvline(selected_epoch,color='black',linestyle=':',label=f'Selected fine-tune epoch {selected_epoch}')
    ax.set(xlabel='Fine-tuning epoch',ylabel='Validation BCE',title='Last-block fine-tuning — validation only')
    ax.legend();fig.tight_layout();fig.savefig(output/'validation_curve.png',dpi=160);plt.close(fig)
    print('Complete:',checkpoint_path,'selected epoch',selected_epoch,flush=True)
    print(json.dumps({'baseline_validation':baseline['video_level'],'candidate_validation':evaluation['val']['video_level'],
                      'baseline_bce':initial_loss,'candidate_bce':evaluation['val']['bce'],'test':'not evaluated'},indent=2),flush=True)


if __name__=='__main__':
    main()
