"""Retain useful original experts while learning from improved branch versions."""
import numpy as np
from .fusion import valid_score


def design(rows,quality=False):
    source=[[s for pair in zip(r['original_scores'],r['branch_scores'],strict=True) for s in pair] for r in rows]
    mask=np.asarray([[valid_score(s) for s in r] for r in source]);p=np.asarray([[s if valid_score(s) else .5 for s in r] for r in source],dtype='float64')
    p=np.clip(p,.0001,.9999);z=np.log(p/(1-p));differences=np.stack([np.abs(p[:,i]-p[:,j])*mask[:,i]*mask[:,j] for i in range(8) for j in range(i+1,8)],axis=1)
    f=np.c_[p-.5,z/8,mask.astype(float),differences]
    if quality:
        summaries=np.asarray([r.get('window_summaries',[0.]*9) for r in rows],dtype='float64').copy()
        for i in range(3):summaries[~mask[:,i*2+1],i*3:i*3+3]=0
        f=np.c_[f,np.asarray([r['quality'] for r in rows]),summaries]
    assert np.isfinite(f).all()
    return f,z,mask


def predict(model,rows):
    f,z,mask=design(rows,model['uses_quality']);outputs=[];weights=[];contributions=[];biases=[]
    for member in model['members']:
        h=np.tanh(f@np.asarray(member['hidden_weight']).T+member['hidden_bias']) if member['hidden'] else f
        gate=h@np.asarray(member['gate_weight']).T+member['gate_bias'];gate=np.where(mask,gate,-1e9);gate-=gate.max(1,keepdims=True)
        w=np.exp(gate)*mask;w/=np.maximum(w.sum(1,keepdims=True),1e-12)
        expert=z*np.logaddexp(0,np.asarray(member['raw_scale']))+member['offset']
        contribution=(w*expert).reshape(-1,4,2).sum(2)
        outputs.append(member['bias']+contribution.sum(1));weights.append(w);contributions.append(contribution);biases.append(member['bias'])
    raw=np.mean(outputs,axis=0);expert_weights=np.mean(weights,axis=0);group_weights=expert_weights.reshape(-1,4,2).sum(2)
    group_logits=np.divide(np.mean(contributions,axis=0),group_weights,out=np.zeros_like(group_weights),where=group_weights>0)
    group_scores=1/(1+np.exp(-np.clip(group_logits,-50,50)))
    cal=model.get('calibration',{'slope':1.,'bias':0.});value=raw*cal['slope']+cal['bias']
    p=1/(1+np.exp(-np.clip(value,-50,50)))
    count=mask.reshape(-1,4,2).any(2).sum(1)
    return p,group_weights,group_scores,count,raw,expert_weights
