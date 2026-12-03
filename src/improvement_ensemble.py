"""Quality-conditioned score weighting shared by fitting and deployment."""
import numpy as np
from .fusion import inputs,member_prediction,predict as original_predict


def design(rows,quality=True):
    f,z,mask=inputs([r['branch_scores'] for r in rows])
    if quality:
        q=np.asarray([r['quality'] for r in rows],dtype='float64')
        summary=np.asarray([r.get('window_summaries',[0.]*9) for r in rows],dtype='float64').copy()
        for i in range(3):summary[~mask[:,i],i*3:i*3+3]=0
        f=np.c_[f,np.clip(q,0,2),np.clip(summary,0,2)]
    assert np.isfinite(f).all()
    return f,z,mask


def ensemble_predict(packet,rows):
    if packet['family']=='current_fusion':
        scores=[r.get('original_scores',r['branch_scores']) for r in rows]
        p,w,n,raw=original_predict(packet['model'],scores)
        return p,w,n,raw
    f,z,mask=design(rows,packet.get('uses_quality',False))
    if packet['family']=='boosted':
        p=packet['estimator'].predict_proba(f)[:,1];raw=np.log(np.clip(p,.0001,.9999)/(1-np.clip(p,.0001,.9999)));w=np.zeros_like(z)
    else:
        outputs=[member_prediction(m,f,z,mask) for m in packet['members']]
        raw=np.mean([o[0] for o in outputs],axis=0);w=np.mean([o[1] for o in outputs],axis=0)
    c=packet.get('calibration',{'slope':1.,'bias':0.});logit=raw*c['slope']+c['bias']
    return 1/(1+np.exp(-np.clip(logit,-50,50))),w,mask.sum(1),raw
