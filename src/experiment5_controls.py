"""Diagnostic temporal controls; never used as real-video predictions or selectors."""
import numpy as np
from .experiment5_common import SEED


def controlled(record,kind,mode):
    arrays=dict(record['arrays']);features=arrays[kind+'_features'].copy();original=record['arrays'][kind+'_features']
    for w in record[kind+'_windows']:
        if mode=='shuffled':
            order=np.random.default_rng(SEED+len(w)).permutation(len(w));features[w]=original[np.asarray(w)[order]]
        elif mode=='repeat_first':features[w]=original[w[0]]
        else:raise ValueError('Unknown diagnostic control')
    arrays[kind+'_features']=features
    return {**record,'arrays':arrays}
