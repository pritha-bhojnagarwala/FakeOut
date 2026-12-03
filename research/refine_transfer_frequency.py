"""Bounded validation-only frequency cost comparison before the test seal."""
from pathlib import Path
import json
import shutil
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from .full_ffpp import digest,write_json
from .extract_motion_upgrade import digest_text
from .transfer_common import weights,cutoff,metrics,selection_loss
from .motion_learning import predict
from .evaluate_transfer import validation_gate

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1'


def main():
    assert not (RUN/'final/selection_lock.json').exists(),'Final test already sealed; do not expand model selection'
    original=RUN/'frequency_uniform'
    if not original.exists():(RUN/'frequency').rename(original)
    output=RUN/'frequency';output.mkdir(exist_ok=True)
    baseline=json.loads((original/'report.json').read_text());manifest=json.loads((RUN/'manifest.json').read_text());lookup={v['video_id']:v for v in manifest['videos']}
    owners={};features={}
    for split in ('train','val'):
        with np.load(ROOT/'runs/frequency_fft_v1'/f'{split}_features.npz',allow_pickle=False) as arrays:
            rows=[lookup[str(i)] for i in arrays['video_ids']];vectors=list(arrays['features'])
        for v in manifest['videos']:
            if v['split']==split and v['domain']!='FF++':
                d=json.loads((RUN/'frequency_features'/(digest_text(v['video_id'])+'.json')).read_text())
                if d['features'] is not None:rows.append(v);vectors.append(d['features'])
        owners[split]=rows;features[split]=np.asarray(vectors)
    base_gate=validation_gate({'frequency':baseline})['frequency']['eligible']
    choices=[(base_gate,selection_loss(baseline['validation_scores']),'uniform',joblib.load(original/'classifier.joblib'),baseline)]
    trials={}
    for profile,factors in [('cdf_real_x2',{'Celeb-DF':2.,'FF++':1.,'LAV-DF':1.}),('cdf_real_focus',{'Celeb-DF':4.,'FF++':.4,'LAV-DF':.2})]:
        mass=weights(owners['train']);negative=np.array([v['label']==0 for v in owners['train']])
        mass[negative]*=np.array([factors[v['domain']] for v in owners['train'] if v['label']==0])
        mass[negative]*=(.5*len(mass))/mass[negative].sum()
        for kind in ('logistic','boosted_7','boosted_15'):
            print('Frequency validation cost comparison',profile,kind,flush=True)
            scaler=StandardScaler().fit(features['train'],sample_weight=mass) if kind=='logistic' else None
            classifier=LogisticRegression(C=.1,max_iter=2000) if kind=='logistic' else HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=int(kind.split('_')[-1]),min_samples_leaf=30,learning_rate=.1,l2_regularization=10.,early_stopping=False,random_state=20261126)
            classifier.fit(scaler.transform(features['train']) if scaler else features['train'],[v['label'] for v in owners['train']],sample_weight=mass)
            model={'kind':kind,'scaler':scaler,'classifier':classifier}
            scores=predict(model,features['val']);rows=[{**v,'score':float(s)} for v,s in zip(owners['val'],scores,strict=True)]
            threshold,domains=cutoff(rows);report={**baseline,'candidate':metrics(rows,threshold),'validation_scores':rows,'threshold':threshold,
                'negative_domain_factors':factors,'selected_family':kind,'by_domain_cutoff':domains}
            eligible=validation_gate({'frequency':report})['frequency']['eligible'];value=selection_loss(rows)
            name=profile+':'+kind;trials[name]={'eligible':eligible,'validation_loss':value,'metrics':report['candidate']}
            choices.append((eligible,value,name,model,report));print(name,trials[name],flush=True)
    eligible,value,name,model,report=min(choices,key=lambda c:(not c[0],c[1]))
    joblib.dump(model,output/'classifier.joblib');report.update(cost_trials=trials,selected_cost_profile=name,test_evaluated=False)
    write_json(output/'report.json',report)
    old=json.loads((original/'model.json').read_text())
    write_json(output/'model.json',{**old,'weights_sha256':digest(output/'classifier.joblib'),'threshold':report['threshold'],
        'selected_family':model['kind'],'selected_cost_profile':name,'negative_domain_factors':report.get('negative_domain_factors'),
        'refinement_source_sha256':digest(__file__)})
    write_json(output/'selection_lock.json',{'model_sha256':digest(output/'model.json'),'weights_sha256':digest(output/'classifier.joblib'),
        'report_sha256':digest(output/'report.json'),'fresh_test_accessed':False,'previous_validation_selection_preserved':str(original),
        'selected_cost_profile':name,'validation_gate_passed':eligible})
    print('COMPLETE bounded frequency refinement',name,'validation gate',eligible,flush=True)


if __name__=='__main__':main()
