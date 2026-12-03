"""Aligned-window weak supervision and bounded fusion, with explicit fallback."""
import json
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from .experiment5_common import ROOT,RUN,PARENT,SEED,initialize,status,logit,sigmoid
from .experiment5_temporal import load_records
from .anchored_fusion import predict as anchored_predict
from .select_improvement_branches import calibrated
from .train_fusion import calibrate,threshold
from .transfer_common import weights,metrics,selection_loss
from .robust_common import objective,lock_config
from .full_ffpp import digest,write_json


def evidence(record,temporal_scores,spatial_cal,temporal_cal,frequency_cal):
    a=record['arrays'];windows=record['dense_windows'];local=[];times=[]
    for index,w in enumerate(windows):
        spatial=float(calibrated([np.mean(a['dense_spatial'][w])],spatial_cal)[0])
        temporal=float(calibrated([temporal_scores[index]],temporal_cal)[0])
        frequency=float(calibrated([np.mean(a['dense_frequency'][w])],frequency_cal)[0])
        local.append([spatial,temporal,frequency,*np.mean(a['dense_quality'][w],axis=0).tolist()])
        stamps=[record['dense_frames'][i]['timestamp_seconds_estimated'] for i in w];times.append([min(stamps),max(stamps)])
    return local,times


def dataset():
    m=initialize();records=load_records(m)
    original=json.loads((PARENT/'selection/development_scores.json').read_text());reference=json.loads((PARENT/'anchored/release/weights.json').read_text())
    base,counts,_,_=anchored_predict(reference,original)
    old={r['video_id']:{**r,'baseline':float(p) if n>=2 else None} for r,p,n in zip(original,base,counts,strict=True)}
    heads={kind:{r['video_id']:r for r in json.loads((RUN/'temporal'/kind/'validation_scores.json').read_text())} for kind in ('sparse','dense')}
    held=[r for r in records if r['video']['partition']=='branch_selection'];cals={};reports={}
    for name in ('spatial','sparse','dense'):
        rows=[]
        for r in held:
            v=r['video']
            raw=float(np.mean(r['arrays']['sparse_spatial'])) if name=='spatial' and len(r['arrays']['sparse_spatial'])>=3 else heads[name].get(v['video_id'],{}).get('score') if name!='spatial' else None
            if raw is not None:rows.append({**v,'score':raw})
        cal=calibrate(logit([r['score'] for r in rows]),rows);values=calibrated([r['score'] for r in rows],cal)
        rows=[{**r,'score':float(p)} for r,p in zip(rows,values,strict=True)];cut=threshold(rows)
        cals[name]={'calibration':cal,'threshold':cut};reports[name]={'selection_loss':objective(rows,[r['video'] for r in held]),'metrics':metrics(rows,cut),'covered':len(rows)}
    chosen=min(('sparse','dense'),key=lambda k:reports[k]['selection_loss'])
    # Check whether a GRU's success depends on ordered changes rather than one image.
    from .experiment5_temporal import Temporal,scores as temporal_scores
    from .experiment5_controls import controlled
    controls={}
    for kind in ('sparse','dense'):
        net=Temporal();net.load_state_dict(torch.load(RUN/'temporal'/kind/'best.pt',map_location='cpu',weights_only=True)['state']);net.eval();controls[kind]={}
        for mode in ('shuffled','repeat_first'):
            values=temporal_scores(net,[controlled(r,kind,mode) for r in held],kind,torch.device('cpu'))
            converted=[{**r,'score':float(p)} for r,p in zip(values,calibrated([r['score'] for r in values],cals[kind]['calibration']),strict=True)]
            controls[kind][mode]=metrics(converted,cals[kind]['threshold'])
    write_json(RUN/'temporal/controls.json',{'metrics':controls,'source_sha256':digest(ROOT/'src/experiment5_controls.py'),
        'selection_uses_controls':False,'limitation':'Sensitivity to shuffled/repeated features is diagnostic; a drop alone does not prove learned forgery motion.'})
    freq_cal=json.loads((PARENT/'model.json').read_text())['branches']['frequency']['calibration']
    out=[]
    for r in records:
        v=r['video']
        if v['partition']=='train':continue
        b=old[v['video_id']]
        if b['baseline'] is None:continue
        spatial=float(calibrated([np.mean(r['arrays']['sparse_spatial'])],cals['spatial']['calibration'])[0]) if len(r['arrays']['sparse_spatial'])>=3 else None
        temporal=heads[chosen].get(v['video_id'],{}).get('score');temporal=float(calibrated([temporal],cals[chosen]['calibration'])[0]) if temporal is not None else None
        dense=heads['dense'].get(v['video_id'],{}).get('window_scores',[])
        local,times=evidence(r,dense,cals['spatial']['calibration'],cals['dense']['calibration'],freq_cal)
        freq=float(np.mean([p[2] for p in local])) if local else None
        out.append({**v,'baseline':b['baseline'],'original_scores':b['original_scores'],'branch_scores':b['branch_scores'],
            'new_scores':[spatial,temporal,freq],'local':local,'times':times})
    descriptors={'temporal_kind':chosen,'calibrations':cals,'frequency_calibration':freq_cal,'branch_comparison':reports}
    write_json(RUN/'branch_selection.json',descriptors);write_json(RUN/'development_scores.json',out)
    return out,descriptors


def design(rows):
    glob=[];local=[];masks=[]
    for r in rows:
        scores=r['branch_scores']+r['new_scores'];available=np.asarray([p is not None for p in scores])
        p=np.asarray([.5 if v is None else v for v in scores]);glob.append([logit(r['baseline'])/8,*logit(p)/8,*available.astype(float)])
        loc=np.zeros((2,10),dtype='float32');mask=np.zeros(2,dtype=bool)
        for i,w in enumerate(r['local'][:2]):loc[i]=[*np.asarray(w[:3])-.5,*logit(w[:3])/8,*w[3:]];mask[i]=True
        local.append(loc);masks.append(mask)
    return np.asarray(glob,dtype='float32'),np.asarray(local,dtype='float32'),np.asarray(masks,dtype=bool)


class WindowFusion(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind;self.global_head=nn.Linear(15,1);self.local_head=nn.Linear(10,1)
        self.attention=nn.Sequential(nn.Linear(10,8),nn.Tanh(),nn.Linear(8,1)) if kind=='aligned_attention' else None
        nn.init.zeros_(self.global_head.weight);nn.init.zeros_(self.global_head.bias);nn.init.zeros_(self.local_head.weight);nn.init.zeros_(self.local_head.bias)
    def forward(self,g,l,mask,offset):
        count=mask.sum(1).clamp(min=1)
        if self.kind=='global_only':weighted=torch.zeros_like(l[:,0])
        elif self.attention is None:weighted=(l*mask[:,:,None]).sum(1)/count[:,None]
        else:
            a=self.attention(l).squeeze(-1).masked_fill(~mask,-1e9).softmax(1)*mask
            weighted=(l*a[:,:,None]).sum(1)
        delta=1.5*torch.tanh(self.global_head(g).squeeze(1)+self.local_head(weighted).squeeze(1))
        # No valid dense clip means no extra evidence: use the unmodified baseline.
        delta=delta*mask.any(1);return offset+delta,delta


def fit(rows,config):
    g,l,m=design(rows);tensors=[torch.from_numpy(x) for x in (g,l,m)];offset=torch.tensor(logit([r['baseline'] for r in rows]),dtype=torch.float32)
    y=torch.tensor([r['label'] for r in rows],dtype=torch.float32);mass=torch.from_numpy(weights(rows));members=[]
    for seed in (SEED,SEED+1,SEED+2):
        torch.manual_seed(seed);model=WindowFusion(config['kind']);opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.05)
        for epoch in range(250):
            opt.zero_grad(set_to_none=True);z,delta=model(*tensors,offset)
            loss=(nn.functional.binary_cross_entropy_with_logits(z,y,reduction='none')*mass).mean()+config['penalty']*(delta.square()*mass).mean()
            assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
        members.append({k:v.detach().tolist() for k,v in model.state_dict().items()})
    return {'config':config,'members':members}


def predict(model,rows,return_raw=False):
    if model.get('baseline_only'):
        values=np.asarray([r['baseline'] for r in rows]);return logit(values) if return_raw else values
    arrays=design(rows);offset=torch.tensor(logit([r['baseline'] for r in rows]),dtype=torch.float32);values=[]
    with torch.inference_mode():
        for state in model['members']:
            net=WindowFusion(model['config']['kind']);net.load_state_dict({k:torch.tensor(v) for k,v in state.items()});net.eval()
            values.append(net(*[torch.from_numpy(a) for a in arrays],offset)[0].numpy())
    raw=np.mean(values,axis=0)
    if return_raw:return raw
    c=model.get('calibration',{'slope':1.,'bias':0.});return sigmoid(raw*c['slope']+c['bias'])


def scored(model,rows):return [{**r,'score':float(p)} for r,p in zip(rows,predict(model,rows),strict=True)]


def main():
    torch.set_num_threads(1)
    if (RUN/'fusion/selection_lock.json').exists():return
    rows,descriptors=dataset();out=RUN/'fusion';out.mkdir(exist_ok=True)
    configs=[{'kind':kind,'penalty':p} for kind in ('global_only','video_summary','aligned_attention') for p in (.1,.5)]
    lock_config(out/'protocol.json',{'configs':configs,'source_sha256':digest(__file__),'data_sha256':digest(RUN/'development_scores.json'),
        'window_labels':'Only video-level labels; local scores are weak evidence, not localization ground truth. Motion is global context only.',
        'extra_retention':'Calibration/secondary FF++ and CDF AUC within 0.5pp; secondary BA within 1.5pp; three-fold source-group cutoff CV BA within 1.5pp. Parents already used these development groups.'})
    fitting=[r for r in rows if r['partition']=='fusion_fit'];cal=[r for r in rows if r['partition']=='calibration'];trials=[]
    groups=[r['domain']+':'+r['group_id'] for r in fitting]
    for i,config in enumerate(configs):
        path=out/f'cv_{i}.json'
        if path.exists():trial=json.loads(path.read_text())
        else:
            oof=[]
            for fold,(a,b) in enumerate(GroupKFold(3).split(fitting,groups=groups),1):
                oof.extend(scored(fit([fitting[j] for j in a],config),[fitting[j] for j in b]));status('fusion_cv',candidate=i+1,fold=fold)
            stresses=[]
            for domain in ('FF++','Celeb-DF'):
                a=[r for r in fitting if r['domain']!=domain];b=[r for r in fitting if r['domain']==domain]
                stresses.append(selection_loss(scored(fit(a,config),b)))
            trial={'config':config,'loss':.75*selection_loss(oof)+.25*max(stresses),'oof':oof};write_json(path,trial)
        trials.append(trial)
    chosen=min(range(len(trials)),key=lambda i:trials[i]['loss']);model=fit(fitting,configs[chosen])
    model['calibration']=calibrate(predict(model,cal,return_raw=True),cal);new=scored(model,cal);model['threshold']=threshold(new)
    baseline_cfg=json.loads((ROOT/'runs/improve_v4/anchored/release/weights.json').read_text());old=[{**r,'score':r['baseline']} for r in cal]
    before=metrics(old,baseline_cfg['threshold']);after=metrics(new,model['threshold'])
    gains={d:after['by_domain'][d]['balanced_accuracy']-before['by_domain'][d]['balanced_accuracy'] for d in ('FF++','Celeb-DF')}
    checks={'per_domain_ba_retained':min(gains.values())>=-.01,'mean_ba_improved':np.mean(list(gains.values()))>=.002,
        'loss_improved':selection_loss(new)<selection_loss(old)*.99,'dense_coverage_retained':sum(bool(r['local']) for r in cal)>=len(cal)*.95}
    secondary=[r for r in rows if r['partition']=='branch_selection'];secondary_new=metrics(scored(model,secondary),model['threshold'])
    secondary_old=metrics([{**r,'score':r['baseline']} for r in secondary],baseline_cfg['threshold'])
    checks['secondary_ba_retained']=all(secondary_new['by_domain'][d]['balanced_accuracy']>=secondary_old['by_domain'][d]['balanced_accuracy']-.015 for d in ('FF++','Celeb-DF'))
    checks['ranking_retained']=all(a['by_domain'][d]['roc_auc']>=b['by_domain'][d]['roc_auc']-.005
        for a,b in [(after,before),(secondary_new,secondary_old)] for d in ('FF++','Celeb-DF'))
    oof_cut=[];cal_groups=[r['domain']+':'+r['group_id'] for r in new];cross_cuts=[]
    for a,b in GroupKFold(3).split(new,groups=cal_groups):
        cut=threshold([new[j] for j in a]);cross_cuts.append(cut)
        oof_cut.extend({**new[j],'score':float(new[j]['score']>=cut)} for j in b)
    cross=metrics(oof_cut,.5)
    checks['cutoff_crossfit_retained']=all(cross['by_domain'][d]['balanced_accuracy']>=before['by_domain'][d]['balanced_accuracy']-.015 for d in ('FF++','Celeb-DF'))
    checks={k:bool(v) for k,v in checks.items()};eligible=all(checks.values())
    report={'selected':configs[chosen],'cv_losses':[t['loss'] for t in trials],'baseline':before,'candidate':after,'checks':checks,'candidate_eligible':eligible,
        'secondary_candidate':secondary_new,'secondary_baseline':secondary_old,'cutoff_crossfit':cross,'crossfit_thresholds':cross_cuts,
        'test_used_for_selection':False,'localization_ground_truth':False}
    write_json(out/'candidate.json',model)
    if not eligible:model={'baseline_only':True,'threshold':baseline_cfg['threshold']}
    write_json(out/'weights.json',model);write_json(out/'report.json',report)
    write_json(out/'selection_lock.json',{'weights_sha256':digest(out/'weights.json'),'candidate_sha256':digest(out/'candidate.json'),
        'report_sha256':digest(out/'report.json'),'source_sha256':digest(__file__),'test_used':False})
    write_json(RUN/'frozen_validation_scores.json',scored(model,rows));status('fusion_complete',candidate_eligible=eligible,checks=checks)


if __name__=='__main__':main()
