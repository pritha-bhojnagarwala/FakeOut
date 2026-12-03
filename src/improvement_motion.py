"""Regularized partial-head motion learning from previously cached OOF scores."""
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .full_ffpp import digest,write_json
from .improvement_policy import RUN,PARENT,SEED,initialize,status
from .robust_common import objective
from .transfer_common import weights


def matrix(rows,maps,keys):return np.asarray([[maps[k].get(v['video_id'],np.nan) for k in keys] for v in rows],dtype='float32')


def features(values):
    mask=np.isfinite(values);p=np.where(mask,values,.5);p=np.clip(p,.0001,.9999)
    return np.c_[np.log(p/(1-p))/8,mask.astype('float32')]


def predict(packet,values):
    x=features(values);x=packet['scaler'].transform(x) if packet['scaler'] is not None else x
    return packet['estimator'].predict_proba(x)[:,1]


def main():
    manifest=initialize();out=RUN/'motion';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    state_paths=sorted((PARENT/'motion').glob('*_state.joblib'))
    states={p.name.removesuffix('_state.joblib'):joblib.load(p) for p in state_paths}
    keys=sorted(states);maps={split:{k:states[k][split] for k in keys} for split in ('train','val')}
    training=[v for v in manifest['videos'] if v['partition']=='train'];validation=[v for v in manifest['videos'] if v['partition']!='train']
    x=matrix(training,maps['train'],keys);valid=np.isfinite(x).sum(1)>=3;x=x[valid];owners=[v for v,keep in zip(training,valid,strict=True) if keep]
    rng=np.random.default_rng(SEED);values=[x];all_owners=list(owners)
    for probability in (.2,.5):
        masked=x.copy();masked[rng.random(masked.shape)<probability]=np.nan;keep=np.isfinite(masked).sum(1)>=3
        values.append(masked[keep]);all_owners.extend(v for v,k in zip(owners,keep,strict=True) if k)
    x=features(np.concatenate(values));y=np.asarray([v['label'] for v in all_owners]);mass=weights(all_owners)
    vx=matrix(validation,maps['val'],keys);keep=np.isfinite(vx).sum(1)>=3
    config={'protocol_sha256':digest(RUN/'protocol.json'),'head_states_sha256':{p.name:digest(p) for p in state_paths},
        'source_sha256':digest(__file__),'training':'Existing source-group OOF train predictions; held-out val heads only used for reporting/branch selection.',
        'minimum_heads':3,'keys':keys,'missing_head_dropout':[.2,.5]}
    write_json(out/'config.json',config)
    trials=[]
    for name,c in [('regularized_partial_logistic_001',.01),('regularized_partial_logistic_01',.1),('small_partial_boosted',None)]:
        path=out/(name+'.joblib')
        if path.exists():packet=joblib.load(path)
        else:
            status('training_motion',candidate=name);print('Improvement motion',name,'training windows',len(x),flush=True)
            scaler=StandardScaler().fit(x,sample_weight=mass) if c else None
            estimator=LogisticRegression(C=c,max_iter=2000) if c else HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=120,l2_regularization=30,early_stopping=False,random_state=SEED)
            estimator.fit(scaler.transform(x) if scaler is not None else x,y,sample_weight=mass)
            packet={'keys':keys,'minimum_heads':3,'scaler':scaler,'estimator':estimator,'config':config}
            joblib.dump(packet,path)
        scores=predict(packet,vx[keep]);rows=[{**v,'score':float(s)} for v,k,s in zip([v for v,k in zip(validation,keep,strict=True) if k],np.ones(sum(keep),bool),scores,strict=True)]
        held=[r for r in rows if r['partition']=='branch_selection'];videos=[v for v in validation if v['partition']=='branch_selection']
        value=objective(held,videos);write_json(out/(name+'_validation_scores.json'),rows)
        trials.append({'name':name,'selection_loss':value,'model_sha256':digest(path)})
        print('Improvement motion candidate',name,'branch selection loss',value,flush=True)
    write_json(out/'complete.json',{'trials':trials,'parent_motion_model':str(PARENT/'motion/model.json')})


if __name__=='__main__':main()
