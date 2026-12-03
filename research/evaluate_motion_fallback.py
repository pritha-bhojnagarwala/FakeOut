"""Audit cached validation scores, freeze routing, then replay existing tests."""
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .motion_learning import predict
from .train_mouth_motion import predict as mouth_predict
from .transfer_common import pool,cutoff
from .robust_common import lock_config
from .recovery_common import ROOT,RUN,TRANSFER,ROBUST,initialize,replay_sets
from .motion_fallback import rows,describe,route


def primary_validation(videos,out):
    path=out/'primary_validation_scores.json'
    if path.exists():return json.loads(path.read_text())
    base=joblib.load(ROOT/'runs/motion_upgrade_dense_heads_v1/classifiers.joblib')
    mouth=joblib.load(ROOT/'runs/motion_mouth_speech_head_v1/classifier.joblib')
    aggregate=joblib.load(ROOT/'runs/motion_upgrade_hybrid_v1/aggregate.joblib')
    records={};mouths={}
    for v in videos:
        key=digest_text(v['video_id']);cdf=v['domain']=='Celeb-DF'
        directory=TRANSFER/'motion_features/records' if cdf else ROOT/'runs/motion_upgrade_v1/records'
        record=json.loads((directory/(key+'.json')).read_text())
        assert record['video']['video_sha256']==v['video_sha256']
        assert digest(record['arrays_path'])==record['arrays_sha256']
        records[v['video_id']]=record
        directory=TRANSFER/'mouth_features' if cdf else ROOT/'runs/motion_mouth_speech_v1'
        data=json.loads((directory/(key+'.json')).read_text());assert data['source_arrays_sha256']==record['arrays_sha256']
        mouths[v['video_id']]=data
    scores={}
    for key,head in base['heads'].items():
        x=[];owners=[];sequences=[]
        for v in videos:
            record=records[v['video_id']]
            ids=[i for i,w in enumerate(record['windows']) if key in w['features']]
            x.extend(record['windows'][i]['features'][key] for i in ids);owners.extend([v]*len(ids))
            if head['kind']=='sequence_tcn' and ids:
                with np.load(record['arrays_path'],allow_pickle=False) as arrays:sequences.extend(arrays['sequences'][ids])
        values=predict(head,np.asarray(x),np.asarray(sequences,dtype='float32') if sequences else None)
        scores[key]={r['video_id']:r['score'] for r in pool(owners,values)}
        print('Motion fallback validation audit',key,len(scores[key]),'videos',flush=True)
    x=[];owners=[]
    for v in videos:
        values=mouths[v['video_id']]['windows'];x.extend(w['features'] for w in values);owners.extend([v]*len(values))
    scores['mouth_speech']={r['video_id']:r['score'] for r in pool(owners,mouth_predict(mouth,np.asarray(x)))}
    eligible=[v for v in videos if all(v['video_id'] in scores[k] for k in aggregate['keys'])]
    x=np.asarray([[scores[k][v['video_id']] for k in aggregate['keys']] for v in eligible])
    result={v['video_id']:float(s) for v,s in zip(eligible,predict(aggregate,x),strict=True)}
    reference=json.loads((TRANSFER/'motion/report.json').read_text())['baseline_scores']
    for v in reference:np.testing.assert_allclose(result[v['video_id']],v['score'],atol=1e-6,rtol=1e-6)
    write_json(path,result);return result


def cached_test_scores(split):
    primary={};secondary={}
    old_directory=(ROOT/'runs/final_remaining_branches_v1/predictions' if split=='ffpp_replay' else
        TRANSFER/('final' if split=='celeb_replay' else 'external')/'records')
    hashes={}
    for path in old_directory.glob('*.json'):
        r=json.loads(path.read_text());v=r['video'];key=v['video_id'];hashes[key]=v['video_sha256']
        primary[key]=r['motion']['score'] if split=='ffpp_replay' else r['prediction']['scores']['baseline']['motion']
    for path in (ROBUST/'evaluation'/split/'records').glob('*.json'):
        r=json.loads(path.read_text());v=r['video'];assert hashes[v['video_id']]==v['video_sha256']
        secondary[v['video_id']]=r['prediction']['scores']['motion']
    return primary,secondary


def main():
    manifest=initialize();out=RUN/'motion_fallback';out.mkdir(exist_ok=True);torch.set_num_threads(1)
    if (out/'completion.json').exists():print('Preserving completed motion fallback comparisons.',flush=True);return
    # Historical seals validate the model/extractor definitions used by cached scores.
    from .evaluate_transfer import model_files
    from .evaluate_robust import frozen_files
    assert model_files()==json.loads((TRANSFER/'final/selection_lock.json').read_text())['files_sha256']
    assert frozen_files()==json.loads((ROBUST/'evaluation/selection_lock.json').read_text())['files_sha256']
    config={'protocol_sha256':digest(RUN/'protocol.json'),'source_sha256':digest(__file__),
        'router_sha256':digest(Path(__file__).with_name('motion_fallback.py')),
        'primary_model_sha256':digest(ROOT/'runs/motion_upgrade_hybrid_v1/model.json'),
        'fallback_model_sha256':digest(ROBUST/'motion/model.json')}
    lock_config(out/'config.json',config)
    videos=[v for v in manifest['videos'] if v['split']=='val']
    primary=primary_validation(videos,out)
    secondary={v['video_id']:v['score'] for v in json.loads((ROBUST/'motion/report.json').read_text())['validation_scores']}
    old=joblib.load(ROOT/'runs/motion_upgrade_hybrid_v1/aggregate.joblib')['threshold']
    new=json.loads((ROBUST/'motion/report.json').read_text())['threshold']
    fallback_val=[{**v,'score':secondary[v['video_id']]} for v in videos if v['video_id'] not in primary and v['video_id'] in secondary]
    primary_val=[{**v,'score':primary[v['video_id']]} for v in videos if v['video_id'] in primary]
    primary_cal,domains=cutoff(primary_val)
    fallback_cal,fallback_domains=cutoff(fallback_val) if any(v['label']==0 for v in fallback_val) else (new,{})
    policies={'preserve_original_decisions':{'primary':old,'fallback':new},
        'validation_fpr_10pct':{'primary':primary_cal,'fallback':fallback_cal}}
    validation={name:describe(rows(videos,primary,secondary,cuts)) for name,cuts in policies.items()}
    write_json(out/'validation_report.json',{'policies':validation,'thresholds':policies,
        'primary_domain_cutoffs':domains,'fallback_domain_cutoffs':fallback_domains,
        'fallback_validation_counts':{d:{str(y):sum(v['domain']==d and v['label']==y for v in fallback_val) for y in (0,1)} for d in sorted({v['domain'] for v in videos})},
        'warning':'Small fallback genuine cohorts give imprecise FPR estimates. No guarantee is made for unseen domains.'})
    lock={'config':config,'policies':policies,'default_policy':'preserve_original_decisions',
        'validation_report_sha256':digest(out/'validation_report.json'),'primary_validation_scores_sha256':digest(out/'primary_validation_scores.json'),
        'test_selection':'Both predeclared policies replayed; no score averaging and no selection from tests.'}
    lock_config(out/'selection_lock.json',lock)
    write_json(out/'model.json',{'format':'availability_motion_fallback_v3','primary_model':str(ROOT/'runs/motion_upgrade_hybrid_v1/model.json'),
        'fallback_model':str(ROBUST/'motion/model.json'),'thresholds':policies['preserve_original_decisions'],
        'selection_lock_sha256':digest(out/'selection_lock.json'),'routing':'primary if finite score exists; otherwise fallback; otherwise unavailable'})
    for split,videos in replay_sets().items():
        primary,secondary=cached_test_scores(split);assert len(primary)==len(secondary)==len(videos)
        output={}
        for name,cuts in policies.items():
            routed=rows(videos,primary,secondary,cuts)
            if name=='preserve_original_decisions':
                assert all(v['flagged']==(primary[v['video_id']]>=old) for v in routed if v['route']=='primary')
            output[name]=describe(routed)
        write_json(out/(split+'.json'),{'split':split,'policies':output,'selection_lock_sha256':digest(out/'selection_lock.json'),
            'independent_new_test':False,'note':'Cached predictions are reused only with their original model/extractor; routing uses availability alone.'})
        print('Motion fallback replay',split,output,flush=True)
    write_json(out/'completion.json',{'state':'complete','primary_decisions_preserved':True,'new_data_used':False})


if __name__=='__main__':main()
