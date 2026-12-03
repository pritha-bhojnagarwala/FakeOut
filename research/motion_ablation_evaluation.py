"""Freeze validation-selected removal models, then describe held-out effects."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .full_ffpp import digest, write_json
from .motion_learning import fit, predict
from .train_full_spatial import summarize
from .train_motion import threshold_at_fpr

DIRECTORY=Path('runs/motion_removal_frozen_v1')


def freeze():
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    paths=[Path('runs/motion_upgrade_dense_heads_v1/training_state.joblib'),
        Path('runs/motion_mouth_speech_head_v1/report.json'),Path('runs/motion_upgrade_hybrid_v1/model.json'),
        Path('runs/motion_upgrade_hybrid_v1/aggregate.joblib'),Path(__file__),Path(__file__).with_name('motion_learning.py')]
    sources={str(p.resolve()):digest(p) for p in paths}
    lock_path=DIRECTORY/'selection_lock.json'
    if lock_path.exists():
        lock=json.loads(lock_path.read_text());assert lock['inputs_sha256']==sources
        assert lock['variants_sha256']==digest(DIRECTORY/'variants.joblib')
        return lock
    state=joblib.load(paths[0]);mouth=json.loads(paths[1].read_text())
    keys=list(state['heads'])+['mouth_speech']
    train={**state['train_scores'],'mouth_speech':{r['video_id']:r['score'] for r in mouth['oof_training_scores']}}
    val={**state['val_scores'],'mouth_speech':{r['video_id']:r['score'] for r in mouth['validation_scores']}}
    train_ids=sorted(set.intersection(*(set(train[k]) for k in keys)))
    val_ids=sorted(set.intersection(*(set(val[k]) for k in keys)))
    videos={r['video_id']:r for r in mouth['oof_training_scores']+mouth['validation_scores']}
    subsets={'full':keys,**{'without_'+k:[x for x in keys if x!=k] for k in keys},
        'mouth_only':['mouth_speech'],
        'without_blink_gaze_boundary':[k for k in keys if k not in ('blinking','gaze','boundary')]}
    variants={};validation={}
    existing=json.loads(Path('runs/motion_upgrade_hybrid_v1/validation_ablation.json').read_text())['variants']
    for name,kept in subsets.items():
        matrix=lambda source,ids:np.asarray([[source[k][i] for k in kept] for i in ids])
        model=fit('logistic',matrix(train,train_ids),None,[videos[i] for i in train_ids],'aggregate')
        scores=predict(model,matrix(val,val_ids))
        rows=[{**videos[i],'score':float(s)} for i,s in zip(val_ids,scores,strict=True)]
        cutoff=threshold_at_fpr(rows,.2175)
        assert cutoff==existing[name]['metrics']['threshold']
        metrics=summarize(rows,cutoff)['overall']
        assert metrics==existing[name]['metrics']
        model.update(keys=kept,threshold=cutoff);variants[name]=model;validation[name]=metrics
    joblib.dump(variants,DIRECTORY/'variants.joblib')
    lock={'utc':datetime.now(timezone.utc).isoformat(),'inputs_sha256':sources,
        'variants_sha256':digest(DIRECTORY/'variants.joblib'),'validation':validation,'full_keys':keys,
        'rule':'Aggregate subset models fit exclusively on saved training OOF predictions; thresholds from the identical validation cohort. No test scores read during freezing.',
        'interpretation':'Predefined descriptive ablations of frozen models. Choosing a subset after seeing held-out results makes that subset a development choice requiring a fresh confirmation set.'}
    write_json(lock_path,lock)
    print('Frozen',len(variants),'motion variants; training and validation only.',flush=True)
    return lock


def evaluate(directory):
    lock=freeze();variants=joblib.load(DIRECTORY/'variants.joblib')
    directory=Path(directory);dataset=directory.name
    target=DIRECTORY/(dataset+'_report.json')
    if target.exists():
        print('Preserving completed ablation report',target,flush=True);return
    # Require the primary final evaluation to finish before reporting variants.
    primary=json.loads((directory/'report.json').read_text())
    records=[];head_rows={};head_thresholds={};head_names={}
    for path in sorted((directory/'predictions').glob('*.json')):
        raw=json.loads(path.read_text());video=raw['video']
        motion=raw['motion'] if 'motion' in raw else raw['result']['branches']['motion']
        available={}
        for c in motion['classifiers']:
            if c['key']=='lip_audio':continue
            head_names[c['key']]=c['name']
            if c['status']=='complete':
                available[c['key']]=c['score'];head_thresholds[c['key']]=c['decision_threshold']
                head_rows.setdefault(c['key'],[]).append({**video,'score':c['score']})
        records.append({'video':video,'scores':available,'motion':motion})
    covered=[r for r in records if all(k in r['scores'] for k in lock['full_keys'])]
    reports={}
    flags={}
    for name,model in variants.items():
        matrix=np.asarray([[r['scores'][k] for k in model['keys']] for r in covered])
        scores=predict(model,matrix) if len(covered) else []
        rows=[{**r['video'],'score':float(s)} for r,s in zip(covered,scores,strict=True)]
        metrics=summarize(rows,model['threshold'])['overall']
        if name=='full':
            np.testing.assert_allclose(scores,[r['motion']['score'] for r in covered],atol=1e-7)
        reports[name]={'metrics':metrics,'covered':len(rows),'keys':model['keys']}
        flags[name]={r['video_id']:r['score']>=model['threshold'] for r in rows}
    baseline=reports['full']['metrics']
    for name,r in reports.items():
        r['accuracy_change_percentage_points']=100*(r['metrics']['accuracy']-baseline['accuracy'])
        r['detection_change_percentage_points']=100*(r['metrics']['recall']-baseline['recall'])
        r['false_positive_change_percentage_points']=100*(r['metrics']['false_positive_rate']-baseline['false_positive_rate'])
        changes={'new_fake_detections':0,'lost_fake_detections':0,'new_real_false_flags':0,'removed_real_false_flags':0}
        for record in covered:
            v=record['video'];i=v['video_id'];before=flags['full'][i];after=flags[name][i]
            if after!=before:
                key=('new_fake_detections' if after else 'lost_fake_detections') if v['label'] else ('new_real_false_flags' if after else 'removed_real_false_flags')
                changes[key]+=1
        r.update(changes)
    heads={key:{'name':head_names[key],'metrics':summarize(rows,head_thresholds[key])['overall'],
        'covered':len(rows)} for key,rows in head_rows.items()}
    write_json(target,{'dataset':dataset,'split':primary.get('split','test'),'expected':len(records),
        'same_full_model_covered_cohort':len(covered),'standalone_classifiers':heads,'variants':reports,
        'primary_report_sha256':digest(directory/'report.json'),
        'selection_lock_sha256':digest(DIRECTORY/'selection_lock.json'),
        'note':'All subset metrics use the same cohort and previously frozen validation thresholds. Thresholds are not matched or tuned on this test. Accuracy, recall and false positives must be considered together. No classifier removed from deployed model.'})
    print('COMPLETE frozen motion ablations for',dataset,'on',len(covered),'common videos.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate',type=Path)
    args=parser.parse_args();torch.set_num_threads(1)
    if args.evaluate:evaluate(args.evaluate)
    else:freeze()


if __name__=='__main__':main()
