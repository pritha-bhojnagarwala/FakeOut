"""OOF motion fitting and validation-only subset/availability comparisons."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold
import torch
from .extract_motion_upgrade import digest_text
from .full_ffpp import digest,write_json
from .motion_learning import predict
from .robust_common import RUN,PARENT,initialize,lock_config,describe,select_tracks
from .robust_motion_model import matrix,supported,subsets,aggregate,masked_training
from .transfer_fit import fit


def main():
    manifest=initialize();out=RUN/'motion';out.mkdir(exist_ok=True);torch.set_num_threads(1)
    if (out/'selection_lock.json').exists():return
    kinds=json.loads((PARENT/'motion/config.json').read_text())['families'];kinds['mouth_speech']='boosted_7'
    config={'protocol_sha256':digest(RUN/'protocol.json'),'extraction_config_sha256':digest(RUN/'extraction_config.json'),
        'sources_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('train_robust_motion.py','robust_motion_model.py','transfer_fit.py')},
        'head_families':kinds,'folds':3,'fake_fitting':'Dominant track only; no false per-person annotation claim.',
        'LAV-DF':'Validation-only genuine stress check, excluded from fitting.',
        'availability':'Default selected among available-evidence candidates only; required-head variants are validation comparators.',
        'head_dropout':[.2,.5]}
    lock_config(out/'config.json',config)
    keys=list(kinds);data={k:{s:{'x':[],'owners':[],'seq':[]} for s in ('train','val')} for k in keys}
    videos={v['video_id']:v for v in manifest['videos'] if v['split']=='val' or v['domain']!='LAV-DF'}
    for number,v in enumerate(videos.values(),1):
        key=digest_text(v['video_id']);record=json.loads((RUN/'features'/(key+'.json')).read_text())
        assert record['video']==v and digest(record['arrays_path'])==record['arrays_sha256']
        mouth=json.loads((RUN/'mouth'/(key+'.json')).read_text());assert mouth['arrays_sha256']==record['arrays_sha256']
        with np.load(record['arrays_path'],allow_pickle=False) as arrays:seq=arrays['sequences']
        for i,w in enumerate(record['motion']['windows']):
            if v['split']=='train' and v['label'] and not w['primary_track']:continue
            owner={**v,'track_id':w['track_id']}
            for name in keys:
                if name in w['features']:
                    d=data[name][v['split']];d['owners'].append(owner);d['x'].append(w['features'][name])
                    if kinds[name]=='sequence_tcn':d['seq'].append(seq[i])
        for w in mouth['windows']:
            if v['split']=='train' and v['label'] and not w['primary_track']:continue
            d=data['mouth_speech'][v['split']];d['owners'].append({**v,'track_id':w['track_id']});d['x'].append(w['features'])
        if number%1000==0:print('Robust motion loading',number,'/',len(videos),flush=True)
    for values in data.values():
        for d in values.values():
            d['x']=np.asarray(d['x'],dtype='float32');d['seq']=np.asarray(d['seq'],dtype='float32') if d['seq'] else None
    training=sorted(v['video_id'] for v in videos.values() if v['split']=='train')
    folds=[(set(np.asarray(training)[a]),set(np.asarray(training)[b])) for a,b in GroupKFold(3).split(training,groups=[videos[i]['group_id'] for i in training])]
    train_scores={};val_scores={};heads={};head_reports={}
    for name in keys:
        path=out/(name+'_state.joblib')
        if path.exists():
            saved=joblib.load(path);assert saved['config']==config
        else:
            d=data[name]['train'];val=data[name]['val'];ids=np.asarray([v['video_id'] for v in d['owners']]);oof=np.zeros(len(ids))
            for fold,(fit_ids,held_ids) in enumerate(folds,1):
                a=np.flatnonzero(np.isin(ids,list(fit_ids)));b=np.flatnonzero(np.isin(ids,list(held_ids)))
                print('Robust motion',name,'OOF fold',fold,flush=True)
                model=fit(kinds[name],d['x'][a],[d['owners'][i] for i in a],key=name,sequences=d['seq'][a] if d['seq'] is not None else None)
                oof[b]=predict(model,d['x'][b],d['seq'][b] if d['seq'] is not None else None)
            head=fit(kinds[name],d['x'],d['owners'],key=name,sequences=d['seq'])
            scores=predict(head,val['x'],val['seq']);rows=select_tracks(val['owners'],scores)
            val_videos=[v for v in videos.values() if v['split']=='val'];report=describe(rows,val_videos)
            head['threshold']=report['threshold'];head['window_threshold']=report['threshold']
            saved={'config':config,'head':head,'train':{r['video_id']:r['score'] for r in select_tracks(d['owners'],oof)},
                'val':{r['video_id']:r['score'] for r in rows},'report':{**report,'validation_scores':rows}}
            temp=path.with_suffix('.tmp');joblib.dump(saved,temp);temp.replace(path)
        heads[name]=saved['head'];train_scores[name]=saved['train'];val_scores[name]=saved['val'];head_reports[name]=saved['report']
        print('Robust motion head complete',name,saved['report']['covered'],'validation inputs',flush=True)
    train_videos=[videos[i] for i in training];val_videos=[v for v in videos.values() if v['split']=='val']
    best=float('inf');chosen=None;trials={};aggregates={}
    for subset,chosen_keys in subsets(keys).items():
        for policy in ('available','required') if subset in ('all','compact') else ('available',):
            x=matrix(train_scores,training,chosen_keys);mask=supported(x,policy)
            owner=[v for v,m in zip(train_videos,mask,strict=True) if m]
            fit_x,fit_owners=masked_training(x[mask],owner) if policy=='available' else (x[mask],owner)
            model=fit('boosted_7',fit_x,fit_owners,minimum_leaf=30)
            model.update(keys=chosen_keys,availability_policy=policy)
            rows=aggregate(model,val_scores,val_videos);report=describe(rows,val_videos)
            name=subset+':'+policy;trials[name]=report;model['threshold']=report['threshold'];aggregates[name]=model
            if policy=='available' and report['selection_loss_with_abstentions']<best:
                best=report['selection_loss_with_abstentions'];chosen=(model,rows,report,name)
            print('Robust motion subset',name,'covered',report['covered'],'loss',report['selection_loss_with_abstentions'],flush=True)
    model,rows,report,name=chosen;model['threshold']=report['threshold']
    joblib.dump(aggregates,out/'aggregate_candidates.joblib')
    joblib.dump({'heads':heads,'aggregate':model},out/'classifiers.joblib')
    write_json(out/'model.json',{'format':'motion_available_heads_v2','threshold':report['threshold'],'selected_subset':name,
        'weights_sha256':digest(out/'classifiers.joblib'),'extraction_config_sha256':config['extraction_config_sha256'],
        'runtime_sha256':{n:digest(Path(__file__).with_name(n)) for n in ('robust_motion_extract.py','robust_tracking.py','robust_motion_model.py','motion_learning.py')}})
    report=dict(report)
    report.update(validation_scores=rows,classifiers=head_reports,trials=trials,selected_subset=name,test_evaluated=False)
    write_json(out/'report.json',report);write_json(out/'selection_lock.json',{'model_sha256':digest(out/'model.json'),'report_sha256':digest(out/'report.json'),'weights_sha256':digest(out/'classifiers.joblib')})
    print('COMPLETE robust motion selection',name,flush=True)


if __name__=='__main__':main()
