"""Fresh GRUs on the matched-pair encoder; choose schedule/epoch on validation."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .recovery_common import RUN,TRANSFER,ENCODER,SEED,initialize
from .robust_common import lock_config,describe,objective
from .train_temporal import TemporalModel
from .transfer_common import weights,pool


def dataset(manifest,schedule,split):
    xs=[];lengths=[];owners=[]
    for v in manifest['videos']:
        if v['split']!=split:continue
        p=RUN/'features'/(digest_text(v['video_id'])+'.json');r=json.loads(p.read_text())
        assert r['video']==v and digest(r['arrays_path'])==r['arrays_sha256']
        with np.load(r['arrays_path'],allow_pickle=False) as arrays:features=arrays['features']
        for w in r['windows'][schedule]:
            assert 3<=len(w)<=8 and len(set(w))==len(w)
            xs.append(features[w+[w[-1]]*(8-len(w))]);lengths.append(len(w));owners.append(v)
    assert owners,'No usable training/validation windows'
    result=TensorDataset(torch.from_numpy(np.asarray(xs,dtype='float32')),torch.tensor(lengths),
        torch.tensor([v['label'] for v in owners],dtype=torch.float32),torch.from_numpy(weights(owners)))
    return result,owners


def evaluate(model,data,owners,device):
    values=[];model.eval()
    with torch.inference_mode():
        for x,lengths,_,_ in DataLoader(data,batch_size=128):values.extend(model(x.to(device),lengths.to(device)).sigmoid().cpu().tolist())
    return pool(owners,values)


def train(schedule,manifest,device):
    out=RUN/'temporal'/schedule;out.mkdir(parents=True,exist_ok=True)
    if (out/'selection_lock.json').exists():return
    config={'protocol_sha256':digest(RUN/'protocol.json'),'feature_config_sha256':digest(RUN/'feature_config.json'),
        'encoder_sha256':digest(ENCODER),'schedule':schedule,'epochs':12,'patience':3,'seed':SEED,
        'learning_rate':.001,'weight_decay':.001,'batch_size':128,'optimizer_imported':False,
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_recovery_gru.py','recovery_features.py','recovery_common.py','train_temporal.py','transfer_common.py')}}
    lock_config(out/'config.json',config)
    print('Loading GRU datasets',schedule,flush=True)
    training,train_owners=dataset(manifest,schedule,'train');validation,val_owners=dataset(manifest,schedule,'val')
    val_videos=[v for v in manifest['videos'] if v['split']=='val']
    print('GRU input windows',schedule,'train',len(training),'validation',len(validation),flush=True)
    torch.manual_seed(SEED);model=TemporalModel().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    history=[];best=float('inf');bad=0;start=1
    def packet(epoch):return {'epoch':epoch,'window':8,'architecture':'gru','minimum':3,'sampling_schedule':schedule,
        'model_state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'config':config}
    if (out/'last.pt').exists():
        r=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert r['config']==config
        model.load_state_dict(r['model_state_dict']);optimizer.load_state_dict(r['optimizer_state_dict'])
        history=r['history'];best=r['best'];bad=r['bad'];start=r['epoch']+1;torch.set_rng_state(r['torch_rng'])
    for epoch in range(start,13):
        if bad>=3:break
        model.train();total=0;count=0
        for x,lengths,y,w in DataLoader(training,batch_size=128,shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            logits=model(x.to(device),lengths.to(device))
            loss=(nn.functional.binary_cross_entropy_with_logits(logits,y.to(device),reduction='none')*w.to(device)).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach().cpu())*len(x);count+=len(x)
        rows=evaluate(model,validation,val_owners,device);value=objective(rows,val_videos)
        history.append({'epoch':epoch,'training_loss':total/count,'validation_loss_with_abstentions':value})
        if value<best:best=value;bad=0;torch.save(packet(epoch),out/'best.pt')
        else:bad+=1
        temp=out/'last.tmp';torch.save({**packet(epoch),'optimizer_state_dict':optimizer.state_dict(),
            'history':history,'best':best,'bad':bad,'torch_rng':torch.get_rng_state()},temp);temp.replace(out/'last.pt')
        write_json(out/'history.json',history);print('Recovery GRU',schedule,history[-1],flush=True)
    saved=torch.load(out/'best.pt',map_location='cpu',weights_only=True);model.load_state_dict(saved['model_state_dict'])
    # Calibrate using the CPU recurrent path used by the inference runtime.
    model=model.cpu()
    rows=evaluate(model,validation,val_owners,torch.device('cpu'));report=describe(rows,val_videos)
    previous=json.loads((TRANSFER/'temporal/report.json').read_text())
    report.update(validation_scores=rows,selected_epoch=saved['epoch'],sampling_schedule=schedule,
        previous_transfer_v1_validation=previous['candidate'],original_validation=previous['baseline_original_cutoff'],test_evaluated=False)
    write_json(out/'report.json',report)
    lock={'epoch':saved['epoch'],'window':8,'threshold':report['threshold'],'sampling_schedule':schedule,
        'checkpoint_sha256':digest(out/'best.pt'),'spatial_checkpoint_sha256':digest(ENCODER),
        'validation_report_sha256':digest(out/'report.json'),'protocol_sha256':digest(RUN/'protocol.json'),
        'rule':'This schedule requires the paired encoder and matching sampling/tracking implementation.'}
    write_json(out/'test_selection_lock.json',lock);(out/'test_selection_lock.sha256').write_text(digest(out/'test_selection_lock.json')+'\n')
    write_json(out/'selection_lock.json',lock)
    print('COMPLETE recovery GRU',schedule,report['metrics'],flush=True)


def main():
    manifest=initialize();assert json.loads((RUN/'feature_status.json').read_text())['state']=='complete'
    torch.set_num_threads(2);device=torch.device('mps');assert torch.backends.mps.is_available()
    for schedule in ('one_hz','four_hz_bursts'):train(schedule,manifest,device)
    reports={s:json.loads((RUN/'temporal'/s/'report.json').read_text()) for s in ('one_hz','four_hz_bursts')}
    choice=min(reports,key=lambda s:reports[s]['selection_loss_with_abstentions'])
    lock_config(RUN/'temporal/selection_lock.json',{'selected_schedule':choice,
        'candidates':{s:digest(RUN/'temporal'/s/'selection_lock.json') for s in reports},'selection':'Validation loss only; both fixed candidates replayed diagnostically.'})


if __name__=='__main__':main()
