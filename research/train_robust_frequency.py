"""Select local frequency models and window pooling using validation only."""
import json
from pathlib import Path
import joblib
import numpy as np
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .motion_learning import predict
from .robust_common import ROOT,RUN,initialize,lock_config,describe
from .robust_frequency import pool_scores
from .transfer_fit import fit


def main():
    manifest=initialize();out=RUN/'frequency';out.mkdir(exist_ok=True)
    if (out/'selection_lock.json').exists():return
    config={'protocol_sha256':digest(RUN/'protocol.json'),'extraction_config_sha256':digest(RUN/'extraction_config.json'),
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_robust_frequency.py','robust_frequency.py','transfer_fit.py')},
        'training_domains':['FF++','Celeb-DF'],'LAV-DF':'genuine validation stress check only; no unmatched-domain training examples',
        'families':['logistic','boosted_7'],'pooling':['mean','upper_quartile'],'logistic_C':.01}
    lock_config(out/'config.json',config)
    data={s:{'x':[],'owners':[],'videos':[]} for s in ('train','val')}
    for v in manifest['videos']:
        if v['split']=='train' and v['domain']=='LAV-DF':continue
        d=data[v['split']];d['videos'].append(v)
        path=RUN/'features'/(digest_text(v['video_id'])+'.json');record=json.loads(path.read_text())
        assert record['video']==v
        assert digest(record['arrays_path'])==record['arrays_sha256']
        with np.load(record['arrays_path'],allow_pickle=False) as arrays:values=arrays['frequency']
        d['x'].extend(values);d['owners'].extend([v]*len(values))
    for d in data.values():d['x']=np.asarray(d['x'],dtype='float32')
    best=float('inf');selected=None;trials={}
    for family in ('logistic','boosted_7'):
        print('Robust frequency fitting',family,'windows',len(data['train']['x']),flush=True)
        path=out/(family+'.joblib')
        if path.exists():model=joblib.load(path)
        else:
            model=fit(family,data['train']['x'],data['train']['owners'],c=.01,minimum_leaf=80);joblib.dump(model,path)
        scores=predict(model,data['val']['x'])
        for pooling in ('mean','upper_quartile'):
            rows=pool_scores(data['val']['owners'],scores,pooling);report=describe(rows,data['val']['videos'])
            key=family+':'+pooling;trials[key]=report
            print('Robust frequency validation',key,report['metrics'],flush=True)
            if report['selection_loss_with_abstentions']<best:
                best=report['selection_loss_with_abstentions'];selected=(model,pooling,rows,report,key)
    model,pooling,rows,report,key=selected;joblib.dump(model,out/'classifier.joblib')
    write_json(out/'model.json',{'format':'local_frequency_v2','pooling':pooling,'threshold':report['threshold'],
        'weights_sha256':digest(out/'classifier.joblib'),'extraction_config_sha256':config['extraction_config_sha256'],
        'extractor_sha256':digest(Path(__file__).with_name('robust_frequency.py'))})
    report=dict(report)
    report.update(validation_scores=rows,trials=trials,selected_candidate=key,test_evaluated=False)
    write_json(out/'report.json',report);write_json(out/'selection_lock.json',{'model_sha256':digest(out/'model.json'),'report_sha256':digest(out/'report.json'),'weights_sha256':digest(out/'classifier.joblib')})
    print('COMPLETE robust frequency selection',key,flush=True)


if __name__=='__main__':main()
