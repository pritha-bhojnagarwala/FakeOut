"""Replay the frozen retention model using the parent campaign's exact records."""
import json
from pathlib import Path
import time
import numpy as np
from .full_ffpp import digest,write_json
from .improvement_policy import ROOT,RUN as PARENT
from .retention_fusion import predict
from .recovery_common import replay_sets
from .report_transfer import paired_interval
from .robust_common import lock_config
from .transfer_common import metrics

RUN=PARENT/'retention'


def seal():
    config=json.loads((RUN/'model.json').read_text());verification=json.loads((RUN/'runtime_verification.json').read_text())
    assert verification['passed'] and verification['model_sha256']==digest(RUN/'model.json')
    out=RUN/'evaluation';out.mkdir(exist_ok=True)
    lock_config(out/'selection_lock.json',{'model_sha256':digest(RUN/'model.json'),'weights_sha256':digest(RUN/'weights.json'),
        'parent_evaluation_lock_sha256':digest(PARENT/'evaluation/selection_lock.json'),'runtime_verification_sha256':digest(RUN/'runtime_verification.json'),
        'evaluator_sha256':digest(__file__),'rule':'All training, calibration and deployment choices frozen before this replay. No fresh independent-test claim.'})
    return config


def main():
    config=seal();model=json.loads((RUN/'weights.json').read_text());out=RUN/'evaluation'
    original=json.loads((ROOT/'runs/fusion_v1/model.json').read_text());tables=[]
    if model['uses_quality']:
        from .improved_predictor import ImprovedPredictor
        pipeline=ImprovedPredictor(PARENT/'model.json')
        from .improvement_models import score_record
        import torch
    for split,videos in replay_sets().items():
        destination=out/split;destination.mkdir(exist_ok=True);records=destination/'records';records.mkdir(exist_ok=True)
        remaining={v['video_sha256']:v for v in videos if not (records/(v['video_sha256']+'.json')).exists()}
        while remaining:
            progressed=False
            for sha,v in list(remaining.items()):
                parent=PARENT/'evaluation'/split/'records'/(sha+'.json')
                if not parent.exists():continue
                r=json.loads(parent.read_text());assert r['video']==v
                quality=[0.]*6;summaries=[0.]*9
                if model['uses_quality']:
                    cp=PARENT/'evaluation/features'/sha;info=json.loads(cp.with_suffix('.json').read_text())
                    with np.load(cp.with_suffix('.npz'),allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
                    quality=arrays['quality'].tolist();summaries=[]
                    for branch in ('spatial','temporal','frequency'):
                        detail=score_record(pipeline.heads[branch],{'arrays':arrays,'windows':info['windows']},torch.device('cpu'),details=True) if branch in pipeline.heads else None
                        summaries.extend(detail['window_summary'] if detail else [0.,0.,0.])
                row={'original_scores':r['original_scores'],'branch_scores':r['selected_scores'],'quality':quality,'window_summaries':summaries}
                p,w,groups,count,_,_=predict(model,[row])
                write_json(records/(sha+'.json'),{'video':v,'score':float(p[0]) if count[0]>=2 else None,
                    'original_fusion_score':r['current_fusion_score'],'parent_fusion_score':r['fusion_score'],
                    'branch_ensemble_scores':groups[0].tolist(),'weights':w[0].tolist(),'source_record_sha256':digest(parent)})
                del remaining[sha];progressed=True
            completed=len(videos)-len(remaining);write_json(RUN/'status.json',{'stage':'diagnostic_replay','split':split,'completed':completed,'expected':len(videos)})
            if progressed:print('Retained fusion replay',split,completed,'/',len(videos),flush=True)
            if remaining:
                status=PARENT/'status.json'
                if status.exists() and json.loads(status.read_text()).get('stage')=='failed':raise RuntimeError('Parent replay failed; inspect parent stage logs')
                time.sleep(10)
        values=[json.loads((records/(v['video_sha256']+'.json')).read_text()) for v in videos]
        results={};scored={}
        for name,key,cut in [('retention','score',model['threshold']),('current_fusion','original_fusion_score',original['threshold']),
                             ('parent_candidate','parent_fusion_score',json.loads((PARENT/'model.json').read_text())['threshold'])]:
            rows=[{**r['video'],'score':r[key]} for r in values if r[key] is not None];scored[name]=rows
            results[name]={'metrics':metrics(rows,cut),'covered':len(rows),'expected':len(videos)}
        write_json(destination/'report.json',{'results':results,'paired_comparison':paired_interval(scored['current_fusion'],scored['retention'],original['threshold'],model['threshold']),
            'independent_new_test':False,'selection_lock_sha256':digest(out/'selection_lock.json')})
        for name,r in results.items():
            m=r['metrics']['overall'];tables.append(f"{split} | {name} | {r['covered']}/{r['expected']} | accuracy={m['accuracy']*100:.2f}% BA={m['balanced_accuracy']*100:.2f}% recall={m['recall']*100:.2f}% FPR={m['false_positive_rate']*100:.2f}%")
        (RUN/'results.txt').write_text('\n'.join(tables)+'\n')
    write_json(out/'complete.json',{'state':'complete','no_test_driven_choices':True})


if __name__=='__main__':main()
