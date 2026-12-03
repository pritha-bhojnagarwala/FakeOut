"""Development-only removal comparisons; never load held-out test predictions."""
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from .full_ffpp import digest, write_json
from .motion_learning import fit, predict, balanced_bce
from .train_full_spatial import summarize
from .train_motion import threshold_at_fpr


def main():
    torch.set_num_threads(1)
    base = Path('runs/motion_upgrade_dense_heads_v1')
    mouth_dir = Path('runs/motion_mouth_speech_head_v1')
    output = Path('runs/motion_upgrade_hybrid_v1/validation_ablation.json')
    state = joblib.load(base/'training_state.joblib')
    mouth = json.loads((mouth_dir/'report.json').read_text())
    keys = list(state['heads'])+['mouth_speech']
    train = {**state['train_scores'], 'mouth_speech': {r['video_id']: r['score'] for r in mouth['oof_training_scores']}}
    val = {**state['val_scores'], 'mouth_speech': {r['video_id']: r['score'] for r in mouth['validation_scores']}}
    external = {**state['external_scores'], 'mouth_speech': {r['video_id']:r['score'] for r in mouth['external_genuine']['scores']}}
    # Identical full-model cohort for every comparison avoids coverage confounds.
    train_ids = sorted(set.intersection(*(set(train[k]) for k in keys)))
    val_ids = sorted(set.intersection(*(set(val[k]) for k in keys)))
    ext_ids = sorted(set.intersection(*(set(external[k]) for k in keys)))
    videos = {r['video_id']:r for r in mouth['oof_training_scores']+mouth['validation_scores']}
    variants = {'full':keys, **{'without_'+k:[x for x in keys if x!=k] for k in keys},
        'mouth_only':['mouth_speech'],
        'without_blink_gaze_boundary':[k for k in keys if k not in ('blinking','gaze','boundary')]}
    reports = {}
    for name, kept in variants.items():
        matrix = lambda source, ids:np.asarray([[source[k][i] for k in kept] for i in ids])
        model = fit('logistic',matrix(train,train_ids),None,[videos[i] for i in train_ids],'aggregate')
        scores = predict(model,matrix(val,val_ids))
        rows = [{**videos[i],'score':float(s)} for i,s in zip(val_ids,scores,strict=True)]
        cutoff = threshold_at_fpr(rows,.2175)
        ext = predict(model,matrix(external,ext_ids))
        reports[name] = {'keys':kept,'metrics':summarize(rows,cutoff)['overall'],
            'balanced_bce':balanced_bce(rows),'external_genuine_count':len(ext),
            'external_genuine_false_flags':int(sum(ext>=cutoff)),
            'external_genuine_false_positive_rate':float(np.mean(ext>=cutoff)),
            'fake_flag_ids':[r['video_id'] for r in rows if r['label']==1 and r['score']>=cutoff]}
        if name=='full':
            saved = json.loads(Path('runs/motion_upgrade_hybrid_v1/report.json').read_text())
            expected = {r['video_id']:r['score'] for r in saved['validation_scores']}
            np.testing.assert_allclose(scores,[expected[i] for i in val_ids],atol=1e-10)
        print(name,{k:reports[name]['metrics'][k] for k in ('recall','false_positive_rate','balanced_accuracy')},
            'external false flags',int(sum(ext>=cutoff)),flush=True)
    full = reports['full']
    for r in reports.values():
        r['detection_change_percentage_points']=100*(r['metrics']['recall']-full['metrics']['recall'])
        r['balanced_bce_change']=r['balanced_bce']-full['balanced_bce']
        r['new_fake_detections']=len(set(r['fake_flag_ids'])-set(full['fake_flag_ids']))
        r['lost_fake_detections']=len(set(full['fake_flag_ids'])-set(r['fake_flag_ids']))
    write_json(output,{'split':'val','test_used':False,'train_cohort':len(train_ids),'val_cohort':len(val_ids),
        'external_genuine_cohort':len(ext_ids),'variants':reports,
        'inputs_sha256':{str(p):digest(p) for p in (base/'training_state.joblib',mouth_dir/'report.json')},
        'note':'Aggregate refitted on existing training OOF scores for each subset. Validation thresholds matched to the same false-positive budget. Exploratory removal evidence only; frozen deployed model unchanged.'})


if __name__=='__main__':
    main()
