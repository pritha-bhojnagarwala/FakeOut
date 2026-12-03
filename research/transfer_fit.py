"""Fixed lightweight classifier families with mixed-domain training weights."""
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .motion_learning import SequenceHead,SEQUENCE_COLUMNS
from .transfer_common import weights


def fit(kind,x,owners,key='aggregate',sequences=None,c=.1,minimum_leaf=80):
    mass=weights(owners);y=np.asarray([r['label'] for r in owners],dtype='float32')
    if kind=='sequence_tcn':
        torch.manual_seed(20261126);torch.set_num_threads(1)
        columns=SEQUENCE_COLUMNS[key];values=sequences[:,:,columns].astype('float32')
        mean=np.average(values.mean(1),axis=0,weights=mass)
        scale=np.sqrt(np.maximum(np.average((values**2).mean(1),axis=0,weights=mass)-mean**2,1e-8))
        values=torch.from_numpy(np.clip((values-mean)/scale,-10,10).astype('float32'))
        target=torch.from_numpy(y);w=torch.from_numpy(mass);model=SequenceHead(len(columns))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
        generator=torch.Generator().manual_seed(20261126)
        for epoch in range(12):
            for ids in torch.randperm(len(values),generator=generator).split(256):
                optimizer.zero_grad(set_to_none=True)
                loss=(nn.functional.binary_cross_entropy_with_logits(model(values[ids]),target[ids],reduction='none')*w[ids]).mean()
                assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        return {'kind':kind,'columns':columns,'mean':mean,'scale':scale,'state':{k:v.detach().numpy() for k,v in model.state_dict().items()}}
    scaler=StandardScaler().fit(x,sample_weight=mass) if kind=='logistic' else None
    classifier=(LogisticRegression(C=c,max_iter=2000) if kind=='logistic' else
        HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=int(kind.split('_')[-1]),
            min_samples_leaf=minimum_leaf,learning_rate=.1,l2_regularization=10.,early_stopping=False,random_state=20261126))
    classifier.fit(scaler.transform(x) if scaler is not None else x,y,sample_weight=mass)
    if kind=='logistic':assert classifier.n_iter_[0]<2000,'Logistic head did not converge'
    return {'kind':kind,'scaler':scaler,'classifier':classifier}
