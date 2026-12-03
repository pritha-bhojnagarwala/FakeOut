"""Adapt named motion heads and their OOF aggregate to mixed-domain footage."""
from collections import defaultdict
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import torch

from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .motion import LANDMARKER,NAMES
from .motion_learning import predict
from .train_mouth_motion import predict as mouth_predict
from .transfer_common import pool,cutoff,metrics,selection_loss
from .transfer_fit import fit

ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/transfer_v1';OUT=RUN/'motion'


def mouth_family(x,owners):
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=20261126).split(x,groups=[v['group_id'] for v in owners]))
    choices={}
    for kind in ('logistic','boosted_7'):
        fitted=fit(kind,x[a],[owners[i] for i in a],c=.01)
        rows=pool([owners[i] for i in b],predict(fitted,x[b]))
        choices[kind]=selection_loss(rows)
    return min(choices,key=choices.get),choices


def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    if (OUT/'selection_lock.json').exists():print('Motion adaptation already selected.',flush=True);return
    assert json.loads((RUN/'mouth_features/status.json').read_text())['state']=='complete'
    manifest=json.loads((RUN/'manifest.json').read_text());videos={v['video_id']:v for v in manifest['videos']}
    assert all(v['split'] in ('train','val') for v in videos.values())
    old=joblib.load(ROOT/'runs/motion_upgrade_dense_heads_v1/classifiers.joblib')
    old_mouth=joblib.load(ROOT/'runs/motion_mouth_speech_head_v1/classifier.joblib')
    old_aggregate=joblib.load(ROOT/'runs/motion_upgrade_hybrid_v1/aggregate.joblib')
    kinds={key:model['kind'] for key,model in old['heads'].items()}
    keys=list(kinds)+['mouth_speech']
    data={k:{s:{'owners':[],'x':[],'seq':[]} for s in ('train','val')} for k in keys}
    encoder_config=json.loads((RUN/'mouth_features/config.json').read_text())
    old_config=json.loads((ROOT/'runs/motion_mouth_speech_v1/config.json').read_text())
    assert encoder_config==old_config,'Mouth feature definition changed'
    for number,v in enumerate(videos.values(),1):
        key=digest_text(v['video_id']);split=v['split'];cdf=v['domain']=='Celeb-DF'
        raw_root=RUN/'motion_features/records' if cdf else ROOT/'runs/motion_upgrade_v1/records'
        mouth_root=RUN/'mouth_features' if cdf else ROOT/'runs/motion_mouth_speech_v1'
        raw=json.loads((raw_root/(key+'.json')).read_text());mouth=json.loads((mouth_root/(key+'.json')).read_text())
        assert raw['video']['video_sha256']==v['video_sha256'] and raw['video']['label']==v['label']
        assert digest(raw['arrays_path'])==raw['arrays_sha256'] and mouth['source_arrays_sha256']==raw['arrays_sha256']
        with np.load(raw['arrays_path'],allow_pickle=False) as arrays:
            seq=arrays['sequences']
        for i,w in enumerate(raw['windows']):
            for name in kinds:
                if name in w['features']:
                    d=data[name][split];d['owners'].append(v);d['x'].append(w['features'][name])
                    if kinds[name]=='sequence_tcn':d['seq'].append(seq[i])
        for w in mouth['windows']:
            d=data['mouth_speech'][split];d['owners'].append(v);d['x'].append(w['features'])
        if number%1000==0:print('Transfer motion records loaded',number,'/',len(videos),flush=True)
    for values in data.values():
        for d in values.values():
            d['x']=np.asarray(d['x']);d['seq']=np.asarray(d['seq'],dtype='float32') if d['seq'] else None
    ids=sorted(v['video_id'] for v in videos.values() if v['split']=='train')
    folds=[(set(np.asarray(ids)[a]),set(np.asarray(ids)[b])) for a,b in GroupKFold(3).split(ids,groups=[videos[i]['group_id'] for i in ids])]
    train_scores={};val_scores={};baseline_scores={};heads={};head_reports={}
    config={'manifest_sha256':digest(RUN/'manifest.json'),'protocol_sha256':digest(RUN/'protocol.json'),
        'families':{**kinds,'mouth_speech':'Nested training-source selection: logistic C=.01 versus boosted_7'},'folds':3,
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_transfer_motion.py','transfer_fit.py','transfer_common.py')},
        'aggregate_candidates':['all_named_heads','without_occlusion'],'threshold_budget_per_domain':.1}
    cp=OUT/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==config
    else:write_json(cp,config)
    for name in keys:
        state_path=OUT/(name+'_state.joblib')
        if state_path.exists():
            saved=joblib.load(state_path);assert saved['config']==config
            train_scores[name]=saved['train'];val_scores[name]=saved['val'];baseline_scores[name]=saved['baseline'];heads[name]=saved['head'];head_reports[name]=saved['report'];continue
        kind=kinds.get(name,'logistic');d=data[name]['train'];val=data[name]['val']
        owner_ids=np.asarray([v['video_id'] for v in d['owners']]);oof=np.zeros(len(owner_ids))
        fold_choices=[]
        for fold,(train_ids,held_ids) in enumerate(folds,1):
            a=np.flatnonzero(np.isin(owner_ids,list(train_ids)));b=np.flatnonzero(np.isin(owner_ids,list(held_ids)))
            print('Transfer motion',name,'OOF fold',fold,flush=True)
            fold_kind=mouth_family(d['x'][a],[d['owners'][i] for i in a])[0] if name=='mouth_speech' else kind
            fold_choices.append(fold_kind)
            model=fit(fold_kind,d['x'][a],[d['owners'][i] for i in a],key=name,
                sequences=d['seq'][a] if d['seq'] is not None else None,c=.01 if name=='mouth_speech' else .1)
            oof[b]=predict(model,d['x'][b],d['seq'][b] if d['seq'] is not None else None)
        train_scores[name]={r['video_id']:r['score'] for r in pool(d['owners'],oof)}
        full_kind,inner_trials=mouth_family(d['x'],d['owners']) if name=='mouth_speech' else (kind,{})
        head=fit(full_kind,d['x'],d['owners'],key=name,sequences=d['seq'],c=.01 if name=='mouth_speech' else .1)
        scores=predict(head,val['x'],val['seq']);rows=pool(val['owners'],scores)
        threshold,_=cutoff(rows);window_threshold,_=cutoff([{**v,'score':float(s)} for v,s in zip(val['owners'],scores,strict=True)])
        head.update(threshold=threshold,window_threshold=window_threshold);heads[name]=head
        val_scores[name]={r['video_id']:r['score'] for r in rows}
        baseline=mouth_predict(old_mouth,val['x']) if name=='mouth_speech' else predict(old['heads'][name],val['x'],val['seq'])
        baseline_scores[name]={r['video_id']:r['score'] for r in pool(val['owners'],baseline)}
        head_reports[name]={'name':NAMES.get(name,'Learned mouth movement'),'metrics':metrics(rows,threshold),'validation_scores':rows,
            'family':full_kind,'oof_fold_choices':fold_choices,'training_inner_trials':inner_trials}
        temporary=state_path.with_suffix('.tmp');joblib.dump({'config':config,'head':head,'train':train_scores[name],
            'val':val_scores[name],'baseline':baseline_scores[name],'report':head_reports[name]},temporary);temporary.replace(state_path)
        print('Transfer motion validation',name,head_reports[name]['metrics'],flush=True)
    train_ids=sorted(set.intersection(*(set(train_scores[k]) for k in keys)))
    val_ids=sorted(set.intersection(*(set(val_scores[k]) for k in keys),*(set(baseline_scores[k]) for k in keys)))
    matrix=lambda source,ids,chosen:np.asarray([[source[k][i] for k in chosen] for i in ids])
    trials={};best=float('inf');selected=None
    for name,chosen in [('all_named_heads',keys),('without_occlusion',[k for k in keys if k!='occlusion'])]:
        model=fit('logistic',matrix(train_scores,train_ids,chosen),[videos[i] for i in train_ids])
        scores=predict(model,matrix(val_scores,val_ids,chosen));rows=[{**videos[i],'score':float(s)} for i,s in zip(val_ids,scores,strict=True)]
        threshold,_=cutoff(rows);value=selection_loss(rows);model.update(keys=chosen,threshold=threshold)
        trials[name]={'validation_loss':value,'metrics':metrics(rows,threshold)}
        if value<best:best=value;selected=(model,rows,threshold,name)
    aggregate,rows,threshold,choice=selected
    old_values=predict(old_aggregate,matrix(baseline_scores,val_ids,old_aggregate['keys']))
    old_rows=[{**videos[i],'score':float(s)} for i,s in zip(val_ids,old_values,strict=True)];old_cutoff,_=cutoff(old_rows)
    base=OUT/'base';mouth_dir=OUT/'mouth';base.mkdir(exist_ok=True);mouth_dir.mkdir(exist_ok=True)
    joblib.dump({'heads':{k:heads[k] for k in kinds},'aggregate':None},base/'classifiers.joblib')
    runtime={n:digest(Path(__file__).with_name(n)) for n in ('motion_learning.py','motion_shared.py','motion.py','motion_measurements.py','face_tracking.py','video_utils.py')}
    write_json(base/'model.json',{'format':'motion_upgrade_v1','mode':'dense','landmarker_sha256':digest(LANDMARKER),
        'extraction_provenance':{'mode':'dense','landmarker_sha256':digest(LANDMARKER)},'runtime_sha256':runtime,'weights_sha256':digest(base/'classifiers.joblib')})
    mh=heads['mouth_speech'];scaler=mh['scaler']
    if scaler is None:scaler=StandardScaler(with_mean=False,with_std=False).fit(data['mouth_speech']['train']['x'])
    joblib.dump({'scaler':scaler,'classifier':mh['classifier']},mouth_dir/'classifier.joblib')
    write_json(mouth_dir/'model.json',{'format':'speech_pretrained_mouth_v1','provenance':encoder_config,
        'threshold':mh['threshold'],'window_threshold':mh['window_threshold'],'weights_sha256':digest(mouth_dir/'classifier.joblib'),'classifier_family':mh['kind'],
        'upstream_sources_sha256':{str(p):digest(p) for p in Path('third_party/lipreading/lipreading').rglob('*.py')}})
    joblib.dump(aggregate,OUT/'aggregate.joblib')
    write_json(OUT/'model.json',{'format':'motion_upgrade_hybrid_v1','mode':'dense','base_model':str(base/'model.json'),
        'base_model_sha256':digest(base/'model.json'),'mouth_model':str(mouth_dir/'model.json'),'mouth_model_sha256':digest(mouth_dir/'model.json'),
        'weights_sha256':digest(OUT/'aggregate.joblib'),'trainer_sha256':digest(__file__)})
    report={'split':'val','candidate':metrics(rows,threshold),'baseline_recalibrated':metrics(old_rows,old_cutoff),
        'baseline_original_cutoff':metrics(old_rows,old_aggregate['threshold']),'validation_scores':rows,'baseline_scores':old_rows,
        'threshold':threshold,'baseline_recalibrated_threshold':old_cutoff,'classifiers':head_reports,
        'aggregate_trials':trials,'selected_aggregate':choice,'test_evaluated':False}
    write_json(OUT/'report.json',report)
    write_json(OUT/'selection_lock.json',{'model_sha256':digest(OUT/'model.json'),'aggregate_sha256':digest(OUT/'aggregate.joblib'),
        'report_sha256':digest(OUT/'report.json'),'protocol_sha256':digest(RUN/'protocol.json'),'fresh_test_accessed':False})
    print('COMPLETE motion transfer selection',choice,report['candidate'],flush=True)


if __name__=='__main__':main()
