"""Availability routing with an exact preserved primary decision boundary."""
import math


def available(score):
    return score is not None and math.isfinite(score) and 0<=score<=1


def route(primary,secondary,cutoffs):
    if available(primary):name,score='primary',primary
    elif available(secondary):name,score='fallback',secondary
    else:return {'route':'unavailable','score':None,'flagged':None,'decision_margin':None}
    threshold=cutoffs[name]
    return {'route':name,'score':float(score),'threshold':threshold,'flagged':score>=threshold,
        'decision_margin':float(score-threshold)}


def rows(videos,primary,secondary,cutoffs):
    return [{**v,**route(primary.get(v['video_id']),secondary.get(v['video_id']),cutoffs)} for v in videos]


def describe(routed):
    """Mixed-route confusion metrics; avoid an arbitrary cross-model ROC score."""
    from collections import Counter
    def measure(items):
        covered=[v for v in items if v['flagged'] is not None]
        tn=sum(v['label']==0 and not v['flagged'] for v in covered)
        fp=sum(v['label']==0 and v['flagged'] for v in covered)
        fn=sum(v['label']==1 and not v['flagged'] for v in covered)
        tp=sum(v['label']==1 and v['flagged'] for v in covered)
        all_real=sum(v['label']==0 for v in items);all_fake=len(items)-all_real
        return {'expected':len(items),'covered':len(covered),'routes':dict(Counter(v['route'] for v in items)),
            'accuracy':(tn+tp)/len(covered) if covered else None,
            'recall':tp/(tp+fn) if tp+fn else None,'false_positive_rate':fp/(tn+fp) if tn+fp else None,
            'balanced_accuracy':.5*(tn/(tn+fp)+tp/(tp+fn)) if tn+fp and tp+fn else None,
            'confusion_matrix_true_rows_predicted_columns_0_1':[[tn,fp],[fn,tp]],
            'detected_fraction_of_all_fake_inputs':tp/all_fake if all_fake else None,
            'genuine_unavailable':all_real-tn-fp,'fake_unavailable':all_fake-fn-tp,
            'roc_auc':None,'auc_note':'Raw scores from separately calibrated routes are not comparable; no combined AUC is claimed.'}
    return {'overall':measure(routed),'by_domain':{d:measure([v for v in routed if v.get('domain','FF++')==d]) for d in sorted({v.get('domain','FF++') for v in routed})}}
