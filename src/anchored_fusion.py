"""Bounded learned corrections to the frozen original fusion logit."""
import numpy as np
from .fusion import predict as reference_predict
from .retention_fusion import design as expert_design


def design(rows,reference):
    _,z,mask=expert_design(rows,False);p=np.where(mask,1/(1+np.exp(-z)),.5)
    base,_,count,_=reference_predict(reference,[r['original_scores'] for r in rows])
    base=np.clip(base,.0001,.9999);offset=np.log(base/(1-base))
    delta=(z[:,1::2]-z[:,::2])*mask[:,1::2]*mask[:,::2]
    features=np.c_[p-.5,z/8,mask.astype(float),delta/8,np.abs(p[:,1::2]-p[:,::2]),offset/8]
    assert np.isfinite(features).all()
    return features,offset,count


def predict(model,rows):
    features,offset,count=design(rows,model['reference'])
    corrections=[model['maximum_correction']*np.tanh(features@np.asarray(m['weight'])+m['bias']) for m in model['members']]
    correction=np.mean(corrections,axis=0);raw=offset+correction
    cal=model.get('calibration',{'slope':1.,'bias':0.});value=raw*cal['slope']+cal['bias']
    return 1/(1+np.exp(-np.clip(value,-50,50))),count,correction,raw
