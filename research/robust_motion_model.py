"""Partial-evidence motion aggregation; no cross-branch fusion."""
import numpy as np
from .motion_learning import predict


def matrix(scores, ids, keys):
    return np.asarray([[scores.get(k,{}).get(i,np.nan) for k in keys] for i in ids],dtype='float32')


def supported(x, policy):
    return np.isfinite(x).all(1) if policy=='required' else np.isfinite(x).any(1)


def masked_training(x, owners, seed=20261127):
    """Label-independent missing-head augmentation, retaining some real evidence."""
    rng=np.random.default_rng(seed);values=[x];rows=list(owners)
    if x.shape[1]>1:
        for probability in (.2,.5):
            masked=x.copy();masked[rng.random(x.shape)<probability]=np.nan
            keep=np.isfinite(masked).any(1)
            values.append(masked[keep]);rows.extend(v for v,m in zip(owners,keep,strict=True) if m)
    return np.concatenate(values),rows


def aggregate(model, scores, videos):
    ids=[v['video_id'] for v in videos];x=matrix(scores,ids,model['keys']);mask=supported(x,model['availability_policy'])
    values=predict(model,x[mask]) if mask.any() else []
    return [{**v,'score':float(s)} for v,s in zip([v for v,m in zip(videos,mask,strict=True) if m],values,strict=True)]


def subsets(keys):
    values={'all':keys,'compact':[k for k in ('blinking','lips','gaze','smoothness','mouth_speech') if k in keys],
        'mouth_only':['mouth_speech']}
    values.update({'without_'+k:[j for j in keys if j!=k] for k in keys})
    return values
