"""Shared class/domain balancing and validation-only transfer selection."""
from collections import Counter,defaultdict
import math
import numpy as np
from .train_spatial import binary_metrics


def weights(owners):
    counts=Counter(r['video_id'] for r in owners);videos={r['video_id']:r for r in owners}
    def category(r):return (r['label'],r.get('domain','FF++'),r['manipulation_type'] if r['label'] else 'real')
    categories=Counter(category(r) for r in videos.values())
    domains={label:{k[1] for k in categories if k[0]==label} for label in (0,1)}
    methods=Counter((label,domain) for label,domain,method in categories)
    assert all(domains.values())
    return np.asarray([len(owners)*.5/len(domains[r['label']])/methods[(r['label'],r.get('domain','FF++'))]/categories[category(r)]/counts[r['video_id']] for r in owners],dtype='float32')


def pool(owners,scores):
    values=defaultdict(list);videos={}
    for r,s in zip(owners,scores,strict=True):values[r['video_id']].append(float(s));videos[r['video_id']]=r
    return [{**videos[k],'score':float(np.mean(v))} for k,v in values.items()]


def bce(rows):
    mass=weights(rows)
    p=np.clip([r['score'] for r in rows],1e-7,1-1e-7);y=np.asarray([r['label'] for r in rows])
    return float(np.average(-y*np.log(p)-(1-y)*np.log1p(-p),weights=mass))


def cutoff(rows,budget=.1):
    # One deployable threshold, selected without dataset identity at inference.
    per_domain={}
    for domain in sorted({r.get('domain','FF++') for r in rows}):
        scores=sorted((r['score'] for r in rows if r['label']==0 and r.get('domain','FF++')==domain),reverse=True)
        if scores:per_domain[domain]=math.nextafter(scores[min(len(scores)-1,math.floor(budget*len(scores)))],math.inf)
    return max(per_domain.values()),per_domain


def metrics(rows,threshold):
    def measure(items):
        m=binary_metrics([r['label'] for r in items],[r['score'] for r in items],threshold)
        if items:
            (tn,fp),(fn,tp)=m['confusion_matrix_true_rows_predicted_columns_0_1']
            m['false_positive_rate']=fp/(tn+fp) if tn+fp else None
            m['balanced_accuracy']=.5*(tn/(tn+fp)+tp/(tp+fn)) if tn+fp and tp+fn else None
        return m
    return {'overall':measure(rows),'by_domain':{d:measure([r for r in rows if r.get('domain','FF++')==d]) for d in sorted({r.get('domain','FF++') for r in rows})}}


def selection_loss(rows):
    losses=[]
    for domain in sorted({r.get('domain','FF++') for r in rows}):
        subset=[r for r in rows if r.get('domain','FF++')==domain]
        if len({r['label'] for r in subset})==2:losses.append(bce(subset))
    return .5*bce(rows)+.5*max(losses)
