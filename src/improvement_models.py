"""Compact branch candidates and their common saved-array runtime."""
import numpy as np
import torch
from torch import nn


class BranchHead(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='linear_anchor':self.network=nn.Linear(512,1)
        elif kind=='small_mlp':self.network=nn.Sequential(nn.LayerNorm(512),nn.Dropout(.2),nn.Linear(512,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,1))
        elif kind in ('gru','delta_gru'):
            self.projection=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU()) if kind=='delta_gru' else nn.Identity()
            self.recurrent=nn.GRU(128 if kind=='delta_gru' else 512,64,batch_first=True)
            self.output=nn.Sequential(nn.Dropout(.15),nn.Linear(64,1))
        elif kind=='spectrum_cnn':
            self.network=nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.GroupNorm(4,16),nn.GELU(),
                nn.Conv2d(16,32,3,2,1),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,48,3,2,1),nn.GELU(),
                nn.Flatten(),nn.Dropout(.2),nn.Linear(48*4*4,64),nn.GELU(),nn.Linear(64,1))
        else:raise ValueError(kind)

    def forward(self,x,lengths=None):
        if self.kind in ('gru','delta_gru'):
            if self.kind=='delta_gru':
                delta=torch.cat([torch.zeros_like(x[:,:1]),x[:,1:]-x[:,:-1]],dim=1)
                x=self.projection(torch.cat([x,delta],dim=2))
            sequence,_=self.recurrent(x)
            return self.output(sequence[torch.arange(len(x),device=x.device),lengths.to(x.device)-1]).squeeze(-1)
        return self.network(x).squeeze(-1)


def score_record(model,record,device,details=False):
    arrays=record['arrays'];kind=model.kind
    if kind in ('gru','delta_gru'):
        windows=record['windows']
        if not windows:return None
        x=np.stack([arrays['features'][w+[w[-1]]*(8-len(w))] for w in windows]);lengths=[len(w) for w in windows]
    elif kind=='spectrum_cnn':
        x=arrays['spectra'].astype('float32');lengths=None
        if len(arrays['features'])<3 or not len(x):return None
    else:
        x=arrays['features'];lengths=None
        if len(x)<3:return None
    values=[];model.eval()
    with torch.inference_mode():
        for start in range(0,len(x),128):
            batch=torch.from_numpy(x[start:start+128]).to(device)
            lens=torch.tensor(lengths[start:start+128]) if lengths is not None else None
            values.extend(model(batch,lens).sigmoid().cpu().tolist())
    score=float(np.mean(values))
    if not details:return score
    if kind in ('gru','delta_gru'):local=values
    else:
        lookup={int(i):float(p) for i,p in zip(arrays['spectral_ids'] if kind=='spectrum_cnn' else range(len(values)),values,strict=True)}
        local=[float(np.mean([lookup[i] for i in w if i in lookup])) for w in record['windows'] if any(i in lookup for i in w)]
    summary=[float(np.quantile(local,.9)),float(np.std(local)),float(np.log1p(len(local))/6)] if local else [0.,0.,0.]
    return {'score':score,'window_summary':summary,'aligned_window_scores':local}
