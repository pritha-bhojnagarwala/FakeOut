"""Adapt frequency scoring on mixed domains, selecting on validation only."""
import json
from pathlib import Path
import time
import joblib
import numpy as np
from scipy.special import expit
from .full_ffpp import digest,write_json
from .motion_learning import predict
from .transfer_common import cutoff,metrics,selection_loss
from .transfer_fit import fit
from .extract_motion_upgrade import digest_text

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1';OUT=RUN/'frequency'


def main():
    while not (RUN/'feature_status.json').exists() or json.loads((RUN/'feature_status.json').read_text())['state']!='complete':
        if (RUN/'feature_status.json').exists() and json.loads((RUN/'feature_status.json').read_text())['state']=='failed':raise RuntimeError('Feature preparation failed')
        time.sleep(15)
    if (OUT/'selection_lock.json').exists():print('Frequency adaptation already selected.',flush=True);return
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((RUN/'manifest.json').read_text());lookup={v['video_id']:v for v in manifest['videos']}
    owners={};features={}
    for split in ('train','val'):
        arrays=np.load(ROOT/'runs/frequency_fft_v1'/f'{split}_features.npz',allow_pickle=False)
        rows=[lookup[str(i)] for i in arrays['video_ids']];vectors=list(arrays['features'])
        for v in manifest['videos']:
            if v['split']==split and v['domain']!='FF++':
                path=RUN/'frequency_features'/(digest_text(v['video_id'])+'.json');data=json.loads(path.read_text())
                assert data['source_sha256']==v['video_sha256']
                if data['features'] is not None:rows.append(v);vectors.append(data['features'])
        owners[split]=rows;features[split]=np.asarray(vectors)
    assert features['train'].shape[1]==206
    parent=json.loads((ROOT/'runs/frequency_fft_v1/report.json').read_text())['results']['dct_fft']
    raw=parent['model'];old=expit(((features['val']-raw['mean'])/raw['scale'])@raw['coefficients']+raw['intercept'])
    old_rows=[{**v,'score':float(s)} for v,s in zip(owners['val'],old,strict=True)]
    baseline_cutoff,_=cutoff(old_rows);trials={};best=float('inf');chosen=None
    for kind in ('logistic','boosted_7','boosted_15'):
        print('Transfer frequency family',kind,flush=True)
        model=fit(kind,features['train'],owners['train'],minimum_leaf=30)
        scores=predict(model,features['val']);rows=[{**v,'score':float(s)} for v,s in zip(owners['val'],scores,strict=True)]
        threshold,domains=cutoff(rows);value=selection_loss(rows)
        trials[kind]={'validation_loss':value,'metrics':metrics(rows,threshold)}
        print('Transfer frequency validation',kind,trials[kind],flush=True)
        if value<best:best=value;chosen=(kind,model,rows,threshold,domains)
    kind,model,rows,threshold,domains=chosen;joblib.dump(model,OUT/'classifier.joblib')
    config={'format':'frequency_transfer_v1','interval_seconds':.5,'threshold':threshold,
        'weights_sha256':digest(OUT/'classifier.joblib'),'protocol_sha256':digest(RUN/'protocol.json'),
        'source_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_transfer_frequency.py','transfer_fit.py','transfer_common.py','train_frequency_fft.py','train_frequency.py')},
        'selected_family':kind,'threshold_rule':'One cutoff meets <=10% genuine validation FPR in each domain','by_domain_cutoff':domains}
    write_json(OUT/'model.json',config)
    report={'split':'val','candidate':metrics(rows,threshold),'baseline_recalibrated':metrics(old_rows,baseline_cutoff),
        'baseline_original_cutoff':metrics(old_rows,parent['metrics']['overall']['threshold']),
        'validation_scores':rows,'baseline_scores':old_rows,'threshold':threshold,
        'baseline_recalibrated_threshold':baseline_cutoff,'trials':trials,'test_evaluated':False}
    write_json(OUT/'report.json',report)
    write_json(OUT/'selection_lock.json',{'model_sha256':digest(OUT/'model.json'),'weights_sha256':digest(OUT/'classifier.joblib'),
        'report_sha256':digest(OUT/'report.json'),'fresh_test_accessed':False})
    print('COMPLETE frequency transfer selection',report['candidate'],flush=True)


if __name__=='__main__':main()
